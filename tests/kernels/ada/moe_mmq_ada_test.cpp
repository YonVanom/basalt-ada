// tests/kernels/ada/moe_mmq_ada_test.cpp - Ada port (WS-MOE): the prompt expert path with the sm_89 kernels against the
// path they replace, bit for bit.  Each case runs the same inputs twice - the old path (mmq::ada_kernels(false):
// llama.cpp's mul_mat_q) and the new one - and compares every output byte.
//
//   - layer cases: one qwen4exp expert layer (kA3b: hidden 2048, expert width 512, 256 experts, top 8) in
//     expert_mmq.cpp's sequence (q8_1 activations, per 16-expert group gate/up, SwiGLU with the scale tails, H to q8_1,
//     down), in place (mmq::point_group) and gathered (mmq::gather_native_group); GU and the FP32 down rows compared.
//     Chunks of 1 .. 16,384 tokens, uniform and skewed routings (so every tile width J and the stream-k fixup of a
//     short last group run), random and adversarial weights and activations.
//   - product cases: single mmq::Context::run products of 1 .. 16 experts, rows not a multiple of 128 (the fallback
//     tiles), every J.
//
// --bench [tokens...]: A/B timing of the layer (old, new alternated, 7 pairs, median), default 1024 4096 16384.
#include "basalt/ggml/ggml.h"
#include "basalt/prefill/moe_mmq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <thread>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace mmq = basalt::prefill::mmq;

namespace {

constexpr int N = 2048, FF = 512, K = 8, E = 256, GROUP = 16;
constexpr size_t GU_ROW = (size_t) N / 64 * 36, D_ROW = (size_t) FF / 64 * 36;
constexpr size_t DOWN_OFF = GU_ROW * 2 * FF, TAIL_OFF = DOWN_OFF + D_ROW * N, BYTES = TAIL_OFF + 16;
constexpr size_t STRIDE = (BYTES + 255) / 256 * 256;

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
// a host-to-device copy the tests' (non-blocking) stream can read at once: a copy from pageable memory may return
// before its DMA lands, and that stream does not wait for the legacy stream
void up(void* dst, const void* src, size_t n, cudaMemcpyKind kind, const char* w) {
    ck(cudaMemcpy(dst, src, n, kind), w);
    ck(cudaDeviceSynchronize(), w);
}
struct Dev {
    void* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t bytes) : n(std::max<size_t>(bytes, 256)) {
        ck(cudaMalloc(&p, n), "malloc");
        ck(cudaMemset(p, 0, n), "memset");
        ck(cudaDeviceSynchronize(), "memset");   // the tests' stream does not wait for the legacy stream
    }
    ~Dev() { cudaFree(p); }
    template <class T> T* as() const { return (T*) p; }
    std::vector<uint8_t> host() const {
        std::vector<uint8_t> h(n);
        ck(cudaMemcpy(h.data(), p, n, cudaMemcpyDeviceToHost), "d2h");
        return h;
    }
};

struct Route {
    int T = 0;
    std::vector<int32_t> cnt, off, src;
    std::vector<int> order;
    std::vector<int32_t> bh;
};

// skew 0: uniform top-8; otherwise expert e is drawn with weight 1 / (e + 1)^skew (distinct experts per token)
Route route(int T, double skew, std::mt19937& rng) {
    Route r;
    r.T = T;
    r.cnt.assign(E, 0);
    std::vector<int32_t> ids((size_t) T * K);
    std::vector<double> w(E);
    std::vector<int> perm(E);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);   // which experts are hot
    for (int e = 0; e < E; ++e) w[(size_t) e] = skew > 0 ? 1.0 / std::pow(e + 1.0, skew) : 1.0;
    for (int t = 0; t < T; ++t) {
        std::vector<double> ww = w;
        for (int k = 0; k < K; ++k) {
            std::discrete_distribution<int> d(ww.begin(), ww.end());
            const int e = d(rng);
            ww[(size_t) e] = 0;
            ids[(size_t) t * K + k] = perm[(size_t) e];
            ++r.cnt[(size_t) perm[(size_t) e]];
        }
    }
    r.off.assign(E + 1, 0);
    for (int e = 0; e < E; ++e) r.off[(size_t) e + 1] = r.off[(size_t) e] + r.cnt[(size_t) e];
    std::vector<int32_t> fill(r.off.begin(), r.off.end() - 1);
    r.src.assign(ids.size(), 0);
    for (size_t i = 0; i < ids.size(); ++i) r.src[(size_t) fill[(size_t) ids[i]]++] = (int32_t) (i / K);
    for (int e = 0; e < E; ++e)
        if (r.cnt[(size_t) e] > 0) r.order.push_back(e);
    const size_t n = r.order.size(), ng = (n + GROUP - 1) / GROUP;
    r.bh.assign(n + 1 + ng * (GROUP + 1), 0);
    for (size_t j = 0; j < n; ++j) r.bh[j] = r.off[(size_t) r.order[j]];
    r.bh[n] = (int32_t) ids.size();
    for (size_t g = 0; g < ng; ++g)
        for (size_t i = 0; i <= GROUP; ++i)
            r.bh[n + 1 + g * (GROUP + 1) + i] = r.bh[std::min(n, g * GROUP + i)] - r.bh[g * GROUP];
    return r;
}

// NVFP4 rows: random codes; scales sane (0x20..0x47) or adversarial (every byte: 0 / 0x7F / bit 7 / subnormals / max)
void fill_nvfp4(uint8_t* p, size_t rows, size_t row_bytes, bool adversarial, std::mt19937& rng) {
    for (size_t r = 0; r < rows; ++r)
        for (size_t blk = 0; blk < row_bytes / 36; ++blk) {
            uint8_t* q = p + r * row_bytes + blk * 36;
            for (int i = 0; i < 4; ++i) {
                if (!adversarial) { q[i] = (uint8_t) (0x20 + rng() % 0x28); continue; }
                const uint32_t c = rng() % 8;
                q[i] = c == 0 ? (uint8_t) rng() : c == 1 ? (uint8_t) (rng() % 8) : c == 2 ? (uint8_t) 0x7E
                     : c == 3 ? (uint8_t) (0x78 + rng() % 8) : (uint8_t) (0x30 + rng() % 0x20);
            }
            for (int i = 4; i < 36; ++i) {
                uint8_t b = (uint8_t) rng();
                if (adversarial && rng() % 4 == 0) b = (uint8_t) ((rng() % 2) ? 0x77 : 0xFF);   // +-6 everywhere (the largest dots)
                q[i] = b;
            }
        }
}

struct Blobs {
    std::vector<uint8_t> host;
    Dev* dev = nullptr;
    std::vector<const uint8_t*> blob;
};

void make_blobs(Blobs& b, bool adversarial, std::mt19937& rng) {
    b.host.assign(STRIDE * E, 0);
    std::uniform_real_distribution<float> ud(0.001f, 0.05f);
    for (int e = 0; e < E; ++e) {
        uint8_t* p = b.host.data() + (size_t) e * STRIDE;
        fill_nvfp4(p, 2 * FF, GU_ROW, adversarial, rng);
        fill_nvfp4(p + DOWN_OFF, N, D_ROW, adversarial, rng);
        const float t4[4] = {ud(rng), ud(rng), ud(rng), 0.0f};
        std::memcpy(p + TAIL_OFF, t4, 16);
    }
    delete b.dev;
    b.dev = new Dev(b.host.size());
    up(b.dev->p, b.host.data(), b.host.size(), cudaMemcpyHostToDevice, "blobs");
    b.blob.resize(E);
    for (int e = 0; e < E; ++e) b.blob[(size_t) e] = b.dev->as<uint8_t>() + (size_t) e * STRIDE;
}

// activations: normal, or adversarial rows (zeros, huge, tiny, one spike, mixed signs of wide range)
std::vector<float> make_x(int T, bool adversarial, std::mt19937& rng) {
    std::vector<float> x((size_t) T * N);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int t = 0; t < T; ++t) {
        float* row = x.data() + (size_t) t * N;
        const int kind = adversarial ? (int) (rng() % 6) : 0;
        for (int c = 0; c < N; ++c) {
            float v = nd(rng);
            switch (kind) {
                case 1: v = 0.0f; break;
                case 2: v *= 1e4f; break;
                case 3: v *= 1e-6f; break;
                case 4: v = c == (int) (rng() % N) ? 300.0f : 0.0f; break;
                case 5: v *= std::ldexp(1.0f, (int) (rng() % 40) - 20); break;
                default: break;
            }
            row[c] = v;
        }
    }
    return x;
}

// one layer's buffers and expert_mmq.cpp's sequence
struct Layer {
    const Route& R;
    const Blobs& B;
    mmq::Context& ctx;
    cudaStream_t s;
    int64_t rows;
    size_t gub, db;
    bool products_only = false;   // time the two products only (no SwiGLU, no H quantization)
    // expert_mmq.cpp's sm_89 path: the gate/up activations quantized once a token and read through the routed rows'
    // token table (Product::y_rows), SwiGLU straight to q8_1 (mmq::swiglu_quantize); otherwise the activations
    // quantized once a routed row, SwiGLU to H, H quantized
    bool token_rows = false;
    Dev xd, srcd, ident, bh, xq, gu, h, hq, dm, ptrs, sc, ggu, gd, xh;
    Layer(const Route& r, const Blobs& b, mmq::Context& c, cudaStream_t st, const std::vector<float>& x)
        : R(r), B(b), ctx(c), s(st), rows((int64_t) r.T * K),
          gub(mmq::matrix_bytes(GGML_TYPE_NVFP4, 2 * FF, N)), db(mmq::matrix_bytes(GGML_TYPE_NVFP4, N, FF)),
          xd(x.size() * 4), srcd((size_t) rows * 4), ident((size_t) rows * 4), bh(r.bh.size() * 4),
          xq(mmq::q8_bytes(rows, N)), gu((size_t) rows * 2 * FF * 4), h((size_t) rows * FF * 4), hq(mmq::q8_bytes(rows, FF)),
          dm((size_t) rows * N * 4), ptrs(3 * mmq::kGatherGroupMax * 8), sc(GROUP * 16), ggu(GROUP * gub + 4096),
          gd(GROUP * db + 4096), xh(x.size() * 2) {
        // the activations as the int8 hc path leaves them: FP16 rows, the FP32 rows their exact widening
        std::vector<__half> h16(x.size());
        std::vector<float> x32(x.size());
        for (size_t i = 0; i < x.size(); ++i) {
            h16[i] = __float2half(x[i]);
            x32[i] = __half2float(h16[i]);
        }
        up(xh.p, h16.data(), h16.size() * 2, cudaMemcpyHostToDevice, "x16");
        up(xd.p, x32.data(), x32.size() * 4, cudaMemcpyHostToDevice, "x");
        up(srcd.p, R.src.data(), R.src.size() * 4, cudaMemcpyHostToDevice, "src");
        up(bh.p, R.bh.data(), R.bh.size() * 4, cudaMemcpyHostToDevice, "bh");
        mmq::iota(ident.as<int32_t>(), rows, s);
    }
    void run(bool in_place) {
        const size_t n = R.order.size();
        if (!products_only) {
            if (token_rows) {   // from the FP16 rows (expert_mmq.cpp after the int8 hc path)
                if (!mmq::quantize_f16(xh.p, xq.p, GGML_TYPE_NVFP4, N, N, R.T, s))
                    mmq::quantize(xd.as<float>(), nullptr, xq.p, GGML_TYPE_NVFP4, N, N, R.T, s);
            }
            else mmq::quantize(xd.as<float>(), srcd.as<int32_t>(), xq.p, GGML_TYPE_NVFP4, N, N, rows, s);
        }
        mmq::GatherGroup gg;
        for (size_t j = 0; j < n; ++j) {
            const size_t q = j % GROUP;
            gg.blob[q] = B.blob[(size_t) R.order[j]];
            gg.n = (int) q + 1;
            if (q + 1 < GROUP && j + 1 < n) continue;
            if (in_place) mmq::point_group(gg, GU_ROW * FF, DOWN_OFF, (const void**) ptrs.p, s, TAIL_OFF, sc.p);
            else mmq::gather_native_group(gg, GU_ROW * FF, gub / 2, DOWN_OFF, db, ggu.p, gub, gd.p, db, s, TAIL_OFF, sc.p);
            gg = mmq::GatherGroup{};
            const size_t j0 = j - q, g = j0 / GROUP;
            const int ngx = (int) (q + 1);
            const int64_t r0 = R.bh[j0], nr = R.bh[j + 1] - r0;
            int64_t maxr = 0;
            for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, R.cnt[(size_t) R.order[i]]);
            const int32_t* rel = bh.as<int32_t>() + n + 1 + g * (GROUP + 1);
            if (!in_place) {
                cudaMemsetAsync(ggu.as<uint8_t>() + (size_t) ngx * gub, 0, 4096, s);
                cudaMemsetAsync(gd.as<uint8_t>() + (size_t) ngx * db, 0, 4096, s);
            }
            mmq::Product p;
            p.w = ggu.p; p.type = GGML_TYPE_NVFP4; p.w_rows = 2 * FF; p.w_cols = N; p.expert_bytes = gub;
            p.n = ngx; p.xq = xq.p; p.bounds = bh.as<int32_t>() + j0; p.ids = ident.as<int32_t>();
            p.total_rows = rows; p.max_rows = maxr; p.dst = gu.as<float>(); p.ld_dst = 2 * FF;
            if (in_place) p.w_ptrs = (const void* const*) ptrs.p;
            if (token_rows) {
                p.y_rows = srcd.as<int32_t>();
                p.y_rows_total = R.T;
            }
            ctx.run(p, s);
            if (!products_only &&   // the sm_89 path: SwiGLU straight to q8_1
                !(token_rows && mmq::swiglu_quantize(gu.as<float>() + r0 * 2 * FF, hq.p, GGML_TYPE_NVFP4, nr, FF, false, s,
                                                     sc.as<float>(), rel, ngx))) {
                mmq::swiglu(gu.as<float>() + r0 * 2 * FF, h.as<float>() + r0 * FF, nr, FF, false, s, sc.as<float>(), rel, ngx);
                mmq::quantize(h.as<float>() + r0 * FF, nullptr, hq.p, GGML_TYPE_NVFP4, FF, FF, nr, s);
            }
            mmq::Product d;
            d.w = gd.p; d.type = GGML_TYPE_NVFP4; d.w_rows = N; d.w_cols = FF; d.expert_bytes = db;
            d.n = ngx; d.xq = hq.p; d.bounds = rel; d.ids = ident.as<int32_t>(); d.total_rows = nr;
            d.max_rows = maxr; d.dst = dm.as<float>() + r0 * N; d.ld_dst = N;
            if (in_place) d.w_ptrs = (const void* const*) ptrs.p + 2 * mmq::kGatherGroupMax;
            ctx.run(d, s);
        }
    }
    void poison() {   // a NaN pattern, so an output the new path left unwritten shows
        ck(cudaMemsetAsync(gu.p, 0xFF, gu.n, s), "poison");
        ck(cudaMemsetAsync(h.p, 0xFF, h.n, s), "poison");
        ck(cudaMemsetAsync(dm.p, 0xFF, dm.n, s), "poison");
    }
};

bool same(const char* what, const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    if (a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size()) == 0) return true;
    size_t i = 0;
    while (i < a.size() && a[i] == b[i]) ++i;
    float fa = 0, fb = 0;
    const size_t w = i / 4 * 4;
    std::memcpy(&fa, a.data() + w, 4);
    std::memcpy(&fb, b.data() + w, 4);
    std::printf("    MISMATCH %s at float %zu: old %.9g new %.9g\n", what, w / 4, fa, fb);
    return false;
}

size_t count_diff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    size_t d = 0;
    for (size_t i = 0; i < a.size(); i += 4) d += std::memcmp(a.data() + i, b.data() + i, 4) != 0;
    return d;
}

// mmq::quantize_f16 against mmq::quantize of the widened rows: every FP16 value class (zero, subnormal, normal, the
// largest, inf, NaN), rows of `cols` values `ld` apart; every byte of the q8_1 rows
void quantize_f16_case(int64_t rows, int64_t cols, int64_t ld, bool adversarial, cudaStream_t s, std::mt19937& rng) {
    std::vector<__half> h16((size_t) rows * ld);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    for (size_t i = 0; i < h16.size(); ++i) {
        float v = nd(rng);
        if (adversarial) {
            const uint32_t c = rng() % 40;
            if (c == 0) v = 0.0f;
            else if (c == 1) v = -0.0f;
            else if (c == 2) v = 65504.0f;
            else if (c == 3) v = 3e-6f;                       // subnormal in FP16
            else if (c == 4) v *= 1e4f;
            else if (c == 5 && rng() % 16 == 0) v = INFINITY;
            else if (c == 6 && rng() % 16 == 0) v = NAN;
        }
        h16[i] = __float2half(v);
    }
    if (adversarial)
        for (int64_t r = 0; r < rows; r += 5)
            for (int64_t c = 0; c < cols; ++c) h16[(size_t) (r * ld + c)] = __float2half(0.0f);
    std::vector<float> x32(h16.size());
    for (size_t i = 0; i < h16.size(); ++i) x32[i] = __half2float(h16[i]);
    Dev hd(h16.size() * 2), fd(x32.size() * 4), q0(mmq::q8_bytes(rows, cols)), q1(mmq::q8_bytes(rows, cols));
    up(hd.p, h16.data(), h16.size() * 2, cudaMemcpyHostToDevice, "x16");
    up(fd.p, x32.data(), x32.size() * 4, cudaMemcpyHostToDevice, "x32");
    ck(cudaMemsetAsync(q0.p, 0x5A, q0.n, s), "poison");
    ck(cudaMemsetAsync(q1.p, 0x5A, q1.n, s), "poison");
    mmq::quantize(fd.as<float>(), nullptr, q0.p, GGML_TYPE_NVFP4, cols, ld, rows, s);
    mmq::ada_kernels(true);
    const bool ran = mmq::quantize_f16(hd.p, q1.p, GGML_TYPE_NVFP4, cols, ld, rows, s);
    ck(cudaStreamSynchronize(s), "quantize_f16");
    const bool ok = ran && same("q8_1 rows", q0.host(), q1.host());
    std::printf("  quantize_f16 rows=%5lld cols=%4lld ld=%4lld%s: %s\n", (long long) rows, (long long) cols, (long long) ld,
                adversarial ? ", adversarial" : "", !ran ? "NOT RUN" : ok ? "bitwise equal" : "DIFFERENT");
    if (!ok) ++g_fail;
}

// mmq::swiglu_quantize against mmq::swiglu + mmq::quantize: `rows` GU rows (gate then up, or interleaved), per-expert
// tails over `n` experts or none, values normal, huge, tiny, zero, inf and NaN; every byte of the q8_1 rows
void swiglu_case(int64_t rows, int64_t n_ff, bool interleaved, int n, bool adversarial, cudaStream_t s, std::mt19937& rng) {
    std::vector<float> g((size_t) rows * 2 * n_ff);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    for (float& v : g) {
        v = nd(rng);
        if (adversarial) {
            const uint32_t c = rng() % 64;
            if (c == 0) v = 0.0f;
            else if (c == 1) v *= 1e6f;
            else if (c == 2) v *= 1e-30f;
            else if (c == 3) v = -v * 40.0f;
            else if (c == 4 && rng() % 64 == 0) v = INFINITY;
            else if (c == 5 && rng() % 64 == 0) v = NAN;
        }
    }
    if (adversarial)
        for (int64_t r = 0; r < rows; r += 7)   // whole zero rows
            std::fill(g.begin() + r * 2 * n_ff, g.begin() + (r + 1) * 2 * n_ff, 0.0f);
    std::vector<int32_t> bounds(1, 0);
    for (int e = 0; e < n; ++e) bounds.push_back(e + 1 == n ? (int32_t) rows : std::min<int32_t>((int32_t) rows, bounds.back() + (int32_t) (rng() % (2 * rows / n + 1))));
    std::vector<float> tails((size_t) std::max(n, 1) * 4);
    std::uniform_real_distribution<float> ud(0.001f, 0.1f);
    for (float& t : tails) t = ud(rng);
    Dev gd(g.size() * 4), hd((size_t) rows * n_ff * 4), bd(bounds.size() * 4), td(tails.size() * 4);
    Dev q0(mmq::q8_bytes(rows, n_ff)), q1(mmq::q8_bytes(rows, n_ff));
    up(gd.p, g.data(), g.size() * 4, cudaMemcpyHostToDevice, "gu");
    up(bd.p, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice, "bounds");
    up(td.p, tails.data(), tails.size() * 4, cudaMemcpyHostToDevice, "tails");
    const float* tail = n > 0 ? td.as<float>() : nullptr;
    ck(cudaMemsetAsync(q0.p, 0x5A, q0.n, s), "poison");
    ck(cudaMemsetAsync(q1.p, 0x5A, q1.n, s), "poison");
    mmq::swiglu(gd.as<float>(), hd.as<float>(), rows, n_ff, interleaved, s, tail, bd.as<int32_t>(), n);
    mmq::quantize(hd.as<float>(), nullptr, q0.p, GGML_TYPE_NVFP4, n_ff, n_ff, rows, s);
    mmq::ada_kernels(true);
    const bool ran = mmq::swiglu_quantize(gd.as<float>(), q1.p, GGML_TYPE_NVFP4, rows, n_ff, interleaved, s, tail,
                                          bd.as<int32_t>(), n);
    ck(cudaStreamSynchronize(s), "swiglu");
    const bool ok = ran && same("q8_1 rows", q0.host(), q1.host());
    std::printf("  swiglu_quantize rows=%5lld n_ff=%4lld %s %2d experts%s: %s\n", (long long) rows, (long long) n_ff,
                interleaved ? "interleaved" : "gate|up    ", n, adversarial ? ", adversarial" : "",
                !ran ? "NOT RUN" : ok ? "bitwise equal" : "DIFFERENT");
    if (!ok) ++g_fail;
}

// the layer three ways: old (mul_mat_q, activations quantized once a routed row), the sm_89 kernel on the same
// activations, the sm_89 kernel reading the tokens' rows (the sm_89 path of expert_mmq.cpp); GU and the down rows
// compared bit for bit with the old run
void layer_case(const char* name, int T, double skew, bool adv_w, bool adv_x, Blobs& B, mmq::Context& ctx,
                cudaStream_t s, std::mt19937& rng) {
    (void) adv_w;
    const Route R = route(T, skew, rng);
    const std::vector<float> x = make_x(T, adv_x, rng);
    Layer L(R, B, ctx, s, x);
    int64_t maxr = 0;
    for (int c : R.cnt) maxr = std::max<int64_t>(maxr, c);
    const unsigned long long products = 2 * ((R.order.size() + GROUP - 1) / GROUP);
    for (const bool in_place : {true, false}) {
        std::vector<uint8_t> gu[3], dm[3];
        unsigned long long on_ada[3] = {};
        for (int mode = 0; mode < 3; ++mode) {
            mmq::ada_kernels(mode != 0);
            L.token_rows = mode == 2;
            if (mode == 2 && !mmq::ada_rows(GGML_TYPE_NVFP4, 2 * FF, N, L.xq.p)) {
                std::printf("    the token-row path is not available\n");
                ++g_fail;
            }
            L.poison();
            const unsigned long long l0 = mmq::ada_kernel_launches();
            L.run(in_place);
            ck(cudaStreamSynchronize(s), "layer");
            on_ada[mode] = mmq::ada_kernel_launches() - l0;
            gu[mode] = L.gu.host();
            dm[mode] = L.dm.host();
        }
        L.token_rows = false;
        std::printf("  %-18s T=%5d experts=%3zu max rows=%5lld %-9s", name, T, R.order.size(), (long long) maxr,
                    in_place ? "in place" : "gathered");
        for (int mode = 1; mode < 3; ++mode) {
            const bool ok_gu = same("GU", gu[0], gu[mode]), ok_dm = same("down rows", dm[0], dm[mode]);
            const bool ran = on_ada[mode] == products;   // every product on the sm_89 kernel
            const bool ok = ok_gu && ok_dm && ran;
            std::printf(" | %s %llu/%llu new: %s", mode == 1 ? "routed rows" : "token rows", on_ada[mode], products,
                        !ran ? "NOT ALL ON THE NEW KERNEL" : ok ? "bitwise equal" : "DIFFERENT");
            if (!ok_gu || !ok_dm) std::printf(" (%zu GU, %zu down floats differ)", count_diff(gu[0], gu[mode]), count_diff(dm[0], dm[mode]));
            if (!ok) ++g_fail;
        }
        if (on_ada[0] != 0) {
            std::printf(" | the old path ran the new kernel");
            ++g_fail;
        }
        std::printf("\n");
    }
}

// one product of `n` experts with `rows[e]` rows each, weights of `w_rows` x `w_cols`
bool product_case(int n, const std::vector<int>& rows, int w_rows, int w_cols, mmq::Context& ctx, cudaStream_t s,
                  std::mt19937& rng) {
    const size_t eb = mmq::matrix_bytes(GGML_TYPE_NVFP4, w_rows, w_cols);
    std::vector<int32_t> bounds(1, 0);
    for (int e = 0; e < n; ++e) bounds.push_back(bounds.back() + rows[(size_t) e]);
    const int64_t total = bounds.back();
    int64_t maxr = 0;
    for (int e = 0; e < n; ++e) maxr = std::max<int64_t>(maxr, rows[(size_t) e]);
    std::vector<uint8_t> w(eb * (size_t) n + 4096, 0);
    fill_nvfp4(w.data(), (size_t) w_rows * n, (size_t) w_cols / 64 * 36, rng() % 2 == 0, rng);
    std::vector<float> x((size_t) total * w_cols);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : x) v = nd(rng);
    Dev wd(w.size()), xd(x.size() * 4), xq(mmq::q8_bytes(total, w_cols)), bd(bounds.size() * 4), ident((size_t) total * 4),
        dst((size_t) total * w_rows * 4);
    up(wd.p, w.data(), w.size(), cudaMemcpyHostToDevice, "w");
    up(xd.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice, "x");
    up(bd.p, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice, "bounds");
    mmq::iota(ident.as<int32_t>(), total, s);
    mmq::quantize(xd.as<float>(), nullptr, xq.p, GGML_TYPE_NVFP4, w_cols, w_cols, total, s);
    std::vector<uint8_t> out[2];
    unsigned long long on_ada = 0;
    for (const bool ada : {false, true}) {
        mmq::ada_kernels(ada);
        const unsigned long long l0 = mmq::ada_kernel_launches();
        ck(cudaMemsetAsync(dst.p, 0xFF, dst.n, s), "poison");
        mmq::Product p;
        p.w = wd.p; p.type = GGML_TYPE_NVFP4; p.w_rows = w_rows; p.w_cols = w_cols; p.expert_bytes = eb;
        p.n = n; p.xq = xq.p; p.bounds = bd.as<int32_t>(); p.ids = ident.as<int32_t>();
        p.total_rows = total; p.max_rows = maxr; p.dst = dst.as<float>(); p.ld_dst = w_rows;
        ctx.run(p, s);
        ck(cudaStreamSynchronize(s), "product");
        out[ada] = dst.host();
        if (ada) on_ada = mmq::ada_kernel_launches() - l0;
    }
    const bool ok = same("product", out[0], out[1]);
    if (!ok) ++g_fail;
    std::printf("  product %2d experts, max rows %4lld, %4d x %4d, %s kernel: %s\n", n, (long long) maxr, w_rows, w_cols,
                on_ada ? "new" : "old", ok ? "bitwise equal" : "DIFFERENT");
    return on_ada != 0;
}

float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

float time_us(cudaStream_t s, const std::function<void()>& f, int reps) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, s);
    for (int i = 0; i < reps; ++i) f();
    cudaEventRecord(e1, s);
    ck(cudaEventSynchronize(e1), "timed");
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return 1e3f * ms / (float) reps;
}

// the GPU's load from other processes: sampled after 300 ms without work of ours
int other_load() {
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    FILE* f = popen("nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i 0", "r");
    if (f == nullptr) return -1;
    int u = -1;
    if (std::fscanf(f, "%d", &u) != 1) u = -1;
    pclose(f);
    return u;
}

// A/B: old (mul_mat_q) and new alternated, `pairs` pairs of 10 runs each, medians; the GPU's other load before each pair
int bench(const std::vector<int>& lens, double skew, bool products_only, bool in_place, int pairs, Blobs& B,
          mmq::Context& ctx, cudaStream_t s, std::mt19937& rng) {
    std::printf("A/B, one qwen4exp expert layer (%s, %s routing %.1f, %s): old = mul_mat_q, new = the sm_89 kernel\n",
                products_only ? "the two MMQ products only" : "expert_mmq.cpp's sequence", skew > 0 ? "skewed" : "uniform",
                skew, in_place ? "in place" : "gathered");
    std::printf("%7s %9s %13s %13s %8s %s\n", "tokens", "max rows", "old us (TF/s)", "new us (TF/s)", "new/old",
                "other GPU load before each pair (%)");
    for (const int T : lens) {
        const Route R = route(T, skew, rng);
        const std::vector<float> x = make_x(T, false, rng);
        Layer L(R, B, ctx, s, x);
        int64_t maxr = 0;
        for (int c : R.cnt) maxr = std::max<int64_t>(maxr, c);
        mmq::ada_kernels(false);
        L.run(in_place);   // the activations quantized (products_only leaves them)
        L.products_only = products_only;
        // new: the sm_89 kernel, and in the whole sequence also the token-row activations (expert_mmq.cpp's sm_89
        // path); the products alone run on the same routed activations
        auto pick = [&](bool ada) {
            mmq::ada_kernels(ada);
            L.token_rows = ada && !products_only;
        };
        for (int w = 0; w < 4; ++w) {
            pick(w % 2 == 1);
            L.run(in_place);
        }
        std::vector<float> to, tn;
        std::string loads;
        for (int pair = 0; pair < pairs; ++pair) {
            loads += (pair ? " " : "") + std::to_string(other_load());
            for (const bool ada : {false, true}) {
                pick(ada);
                (ada ? tn : to).push_back(time_us(s, [&] { L.run(in_place); }, 10));
            }
        }
        const float mo = median(to), mn = median(tn);
        const double flop = 2.0 * (double) T * K * (2.0 * FF * N + (double) N * FF);
        std::printf("%7d %9lld %7.0f (%3.0f) %7.0f (%3.0f) %8.3f %s\n", T, (long long) maxr, mo, flop / mo * 1e-6, mn,
                    flop / mn * 1e-6, mn / mo, loads.c_str());
        std::fflush(stdout);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    if (prop.major != 8 || prop.minor != 9) {
        std::printf("SKIP: needs an sm_89 card (found %d.%d)\n", prop.major, prop.minor);
        return 77;
    }
    std::mt19937 rng(20261208);
    cudaStream_t s;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    mmq::Context ctx;
    Blobs B;
    const bool want_bench = argc > 1 && std::string(argv[1]) == "--bench";
    if (want_bench) {   // --bench [--products] [--gathered] [--skew S] [--pairs P] tokens...
        std::vector<int> lens;
        bool products = false, in_place = true;
        double skew = 0.0;
        int pairs = 7;
        for (int i = 2; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--products") products = true;
            else if (a == "--gathered") in_place = false;
            else if (a == "--skew" && i + 1 < argc) skew = std::atof(argv[++i]);
            else if (a == "--pairs" && i + 1 < argc) pairs = std::atoi(argv[++i]);
            else lens.push_back(std::atoi(argv[i]));
        }
        if (lens.empty()) lens = {1024, 4096, 16384};
        make_blobs(B, false, rng);
        bench(lens, skew, products, in_place, pairs, B, ctx, s, rng);
        mmq::ada_kernels(true);
        cudaStreamDestroy(s);
        return 0;
    }
    std::printf("layer cases, sane weights\n");
    make_blobs(B, false, rng);
    layer_case("uniform", 1, 0.0, false, false, B, ctx, s, rng);
    layer_case("uniform", 7, 0.0, false, false, B, ctx, s, rng);
    layer_case("uniform", 61, 0.0, false, false, B, ctx, s, rng);
    layer_case("uniform", 333, 0.0, false, false, B, ctx, s, rng);
    layer_case("uniform", 1024, 0.0, false, false, B, ctx, s, rng);
    layer_case("skewed 1.0", 1536, 1.0, false, false, B, ctx, s, rng);
    layer_case("uniform", 4096, 0.0, false, false, B, ctx, s, rng);
    layer_case("skewed 0.6", 4099, 0.6, false, false, B, ctx, s, rng);
    layer_case("uniform", 16384, 0.0, false, false, B, ctx, s, rng);
    layer_case("adversarial x", 2048, 0.3, false, true, B, ctx, s, rng);
    std::printf("layer cases, adversarial weights\n");
    make_blobs(B, true, rng);
    layer_case("adversarial w", 1000, 0.0, true, false, B, ctx, s, rng);
    layer_case("adversarial w, x", 3000, 0.8, true, true, B, ctx, s, rng);
    layer_case("adversarial w, x", 8192, 0.2, true, true, B, ctx, s, rng);
    std::printf("quantize_f16 cases\n");
    quantize_f16_case(1, 2048, 2048, false, s, rng);
    quantize_f16_case(3001, 2048, 2048, false, s, rng);
    quantize_f16_case(3001, 2048, 2048, true, s, rng);
    quantize_f16_case(77, 2000, 2004, true, s, rng);   // a row shorter than its padding, rows apart
    std::printf("swiglu cases\n");
    swiglu_case(1, 512, false, 1, false, s, rng);
    swiglu_case(777, 512, false, 16, false, s, rng);
    swiglu_case(777, 512, false, 16, true, s, rng);
    swiglu_case(5000, 512, false, 9, true, s, rng);
    swiglu_case(300, 512, false, 0, true, s, rng);      // no tails
    swiglu_case(300, 512, true, 5, true, s, rng);       // interleaved gate/up
    swiglu_case(129, 136, false, 3, true, s, rng);      // a row shorter than its 512-value padding
    std::printf("product cases\n");
    auto want = [&](bool ran, bool expected) {
        if (ran != expected) { std::printf("    expected the %s kernel\n", expected ? "new" : "old"); ++g_fail; }
    };
    // 16 experts (the qwen4exp group): every tile width (max rows 1 .. 300)
    for (int maxr : {1, 9, 16, 17, 31, 32, 33, 50, 64, 65, 80, 96, 97, 120, 128, 129, 200, 256, 257, 300}) {
        std::vector<int> rows(16);
        for (int e = 0; e < 16; ++e) rows[(size_t) e] = e == 0 ? maxr : (int) (rng() % (unsigned) (maxr + 1));
        want(product_case(16, rows, 1024, 2048, ctx, s, rng), true);
        want(product_case(16, rows, 2048, 512, ctx, s, rng), true);
    }
    // fewer experts (a chunk's last group): mul_mat_q splits tiles between blocks (stream-k fixup) - the new kernel does
    // the same split
    for (int n = 1; n < 16; n += (n < 4 ? 1 : 5)) {
        std::vector<int> rows((size_t) n);
        for (int J = 8; J <= 136; J += 32) {
            for (int e = 0; e < n; ++e) rows[(size_t) e] = (int) (rng() % (unsigned) J) + (e == 0 ? J - (int) (rng() % 3) : 0);
            want(product_case(n, rows, 1024, 2048, ctx, s, rng), true);
            want(product_case(n, rows, 2048, 512, ctx, s, rng), true);
        }
    }
    for (int n : {1, 5, 16}) {
        std::vector<int> rows((size_t) n);
        for (int e = 0; e < n; ++e) rows[(size_t) e] = 1 + (int) (rng() % 300);
        want(product_case(n, rows, 200, 512, ctx, s, rng), false);    // rows not a multiple of 128: mul_mat_q's fallback tiles
        want(product_case(n, rows, 1024, 1152, ctx, s, rng), false);  // K not a multiple of 256
        want(product_case(n, rows, 1024, 1280, ctx, s, rng), true);   // another K
    }
    mmq::ada_kernels(true);
    cudaStreamDestroy(s);
    std::printf("%s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
