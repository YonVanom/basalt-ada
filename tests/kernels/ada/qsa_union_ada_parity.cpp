// tests/kernels/ada/qsa_union_ada_parity.cpp - WS-ATTN: the prompt path's block-union attention on sm_89
// (qsa_prompt_attn_union / _bf16, src/models/qwen4exp/kernels/qsa_prompt_union.cu) with the Ada split-D kernel
// (split_ada_kernel) against the kernels as ported (BASALT_QSA_ADA_ATTN=old: split_d_kernel) and an FP64 host
// reference. Int8 KV in pages of 4 cells (shuffled page table), Qwen4-35B-A3B's 16 query heads over 2 KV heads.
// Selections: tiles of 8 queries alternating between a shared recent window (the union path) and independent random
// older blocks (past the union cap: split-D), so one call runs both kernels; plus the identity edge (2,100 cells) and
// a context below the selection width (every cell). Checks:
//   1. BF16 gated (the engine's call, the o-projection's int8 rows bound): FP16 rows, int8 codes and row scales
//      bitwise the old path's;
//   2. FP32 ungated rows bitwise the old path's, and against FP64 within 1.5e-3 of the output scale (the tensor-core
//      bound of qsa_prompt_attn_parity);
//   3. a query's rows do not depend on the call: sub-batches at other offsets give its bits (tiles of the same 8
//      queries; with BASALT_QSA_UNION_CAP=1, every tile split-D, at any offset, a batch of one included).
// Usage: qsa_union_ada_parity [allsplit]   (allsplit: BASALT_QSA_UNION_CAP=1 for the whole process)
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
template <typename T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T) + 64), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return h;
}
float h2f(uint16_t b) { return __half2float(__ushort_as_half(b)); }
uint16_t f2h(float f) {
    const __half h = __float2half(f);
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}
uint16_t bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float bf2f(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
void mode(const char* m) { setenv("BASALT_QSA_ADA_ATTN", m, 1); }

int run(int64_t ctx, int64_t nq, bool allsplit) {
    k::QsaShapes s = k::qsa_real_shapes();
    s.n_head = 16;
    const int64_t NH = s.n_head, NKV = s.n_head_kv, HD = s.head_dim, PS = s.page_size;
    const int64_t pages = (ctx + PS - 1) / PS, rows = pages * NKV * PS;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    std::mt19937 rng((uint32_t) (ctx + nq));
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> code(-127, 127);
    std::uniform_real_distribution<float> sc(0.005f, 0.03f);
    std::vector<int8_t> kq((size_t) (rows * HD)), vq(kq.size());
    std::vector<uint16_t> ks((size_t) (rows * 4)), vs(ks.size());
    for (auto& x : kq) x = (int8_t) code(rng);
    for (auto& x : vq) x = (int8_t) code(rng);
    for (auto& x : ks) x = f2h(sc(rng));
    for (auto& x : vs) x = f2h(sc(rng));
    std::vector<int32_t> table((size_t) pages);
    for (int64_t i = 0; i < pages; ++i) table[(size_t) i] = (int32_t) i;
    std::shuffle(table.begin(), table.end(), rng);
    // the selections: queries at ctx - nq .. ctx - 1; even tiles share a window of recent blocks plus a fixed older
    // set, odd tiles draw their older blocks independently (their union passes the cap)
    std::vector<int32_t> ids((size_t) (nq * cap), 0), steps((size_t) (nq * k::kStepCount), 0);
    std::vector<int32_t> shared_old;
    for (int64_t i = 0; i < nq; ++i) {
        const int64_t pos = ctx - nq + i, nkv = pos + 1, nbid = nkv / 4, w = k::qsa_selection_width(nkv, s);
        int32_t* st = steps.data() + i * k::kStepCount;
        st[k::kStepPos] = (int32_t) pos;
        st[k::kStepNKv] = (int32_t) nkv;
        st[k::kStepNBid] = (int32_t) nbid;
        st[k::kStepWidth] = (int32_t) w;
        int32_t* out = ids.data() + i * cap;
        if (nkv <= w) {
            for (int64_t c = 0; c < nkv; ++c) out[c] = (int32_t) c;
            continue;
        }
        const int64_t tail = nkv % 4, nblk = (w - tail + 3) / 4, recent = std::min<int64_t>(64, nblk);
        std::vector<int32_t> blocks;
        for (int64_t b = nbid - recent; b < nbid; ++b) blocks.push_back((int32_t) b);
        const int64_t older = nblk - recent, pool = nbid - recent;
        std::uniform_int_distribution<int64_t> any(0, pool - 1);
        std::vector<char> in((size_t) pool, 0);
        if ((i / 8) % 2 == 0) {
            if ((int64_t) shared_old.size() < older) {
                shared_old.clear();
                std::vector<int32_t> all((size_t) pool);
                for (int64_t b = 0; b < pool; ++b) all[(size_t) b] = (int32_t) b;
                std::shuffle(all.begin(), all.end(), rng);
                shared_old.assign(all.begin(), all.begin() + std::min<int64_t>(pool, older + 8));
            }
            int64_t n = 0;
            for (int32_t b : shared_old)
                if (n < older && b < pool) { blocks.push_back(b); ++n; }
        } else {
            for (int64_t n = 0; n < older;) {
                const int32_t b = (int32_t) any(rng);
                if (!in[(size_t) b]) { in[(size_t) b] = 1; blocks.push_back(b); ++n; }
            }
        }
        std::sort(blocks.begin(), blocks.end());
        int64_t n = 0;
        for (int32_t b : blocks)
            for (int c = 0; c < 4 && n < w - tail; ++c) out[n++] = b * 4 + c;
        for (int64_t c = 0; c < tail; ++c) out[n++] = (int32_t) (nbid * 4 + c);
        std::sort(out, out + n);
    }
    std::vector<float> q((size_t) (nq * NH * HD)), qf((size_t) (nq * NH * 2 * HD));
    for (auto& x : q) x = bf2f(bf16(2.0f * nd(rng)));   // BF16 values, so the FP32 and BF16 calls read the same q
    for (auto& x : qf) x = bf2f(bf16(3.0f * nd(rng)));
    std::vector<uint16_t> qb(q.size()), qfb(qf.size());
    for (size_t i = 0; i < q.size(); ++i) qb[i] = bf16(q[i]);
    for (size_t i = 0; i < qf.size(); ++i) qfb[i] = bf16(qf[i]);

    k::QsaAttnPools pl;
    pl.k_q = up(kq); pl.v_q = up(vq); pl.k_scale = up(ks); pl.v_scale = up(vs);
    pl.page_table = up(table);
    const int32_t* d_ids = up(ids);
    const int32_t* d_steps = up(steps);
    const float* d_q = up(q);
    const uint16_t* d_qb = up(qb);
    const uint16_t* d_qfb = up(qfb);
    const uint64_t sbytes = k::qsa_prompt_union_scratch_bytes(nq);
    void* scratch = nullptr;
    float *d_attn = nullptr, *d_scales = nullptr;
    uint16_t* d_o16 = nullptr;
    int8_t* d_codes = nullptr;
    ck(cudaMalloc(&scratch, sbytes), "malloc");
    ck(cudaMalloc(&d_attn, nq * NH * HD * 4), "malloc");
    ck(cudaMalloc(&d_o16, nq * NH * HD * 2), "malloc");
    ck(cudaMalloc(&d_codes, nq * NH * HD), "malloc");
    ck(cudaMalloc(&d_scales, nq * 4), "malloc");
    const size_t ne = (size_t) (nq * NH * HD);
    struct Out {
        std::vector<float> f32;
        std::vector<uint16_t> o16;
        std::vector<int8_t> codes;
        std::vector<float> scales;
    };
    // the calls at queries [at, at + m) of the chunk
    auto f32_call = [&](int64_t at, int64_t m) {
        if (!k::qsa_prompt_attn_union(d_q + at * NH * HD, pl, d_ids + at * cap, d_steps + at * k::kStepCount, cap, s,
                                      d_attn, nullptr, nullptr, m, scratch, sbytes, nullptr)) {
            std::fprintf(stderr, "qsa_prompt_attn_union refused\n");
            std::exit(2);
        }
        ck(cudaDeviceSynchronize(), "f32 call");
        return down(d_attn, (size_t) (m * NH * HD));
    };
    auto bf_call = [&](int64_t at, int64_t m, Out& o) {
        ck(cudaMemset(d_codes, 0, ne), "memset");
        if (!k::qsa_prompt_attn_union_bf16(d_qb + at * NH * HD, pl, d_ids + at * cap, d_steps + at * k::kStepCount, cap,
                                           s, d_qfb + at * NH * 2 * HD, d_o16, m, scratch, sbytes, nullptr, d_codes,
                                           d_scales)) {
            std::fprintf(stderr, "qsa_prompt_attn_union_bf16 refused\n");
            std::exit(2);
        }
        ck(cudaDeviceSynchronize(), "bf16 call");
        o.o16 = down(d_o16, (size_t) (m * NH * HD));
        o.codes = down(d_codes, (size_t) (m * NH * HD));
        o.scales = down(d_scales, (size_t) m);
    };
    Out old_o, new_o;
    mode("old");
    old_o.f32 = f32_call(0, nq);
    bf_call(0, nq, old_o);
    mode("new");
    new_o.f32 = f32_call(0, nq);
    bf_call(0, nq, new_o);
    const bool same_bf = old_o.o16 == new_o.o16 && old_o.codes == new_o.codes &&
                         std::memcmp(old_o.scales.data(), new_o.scales.data(), (size_t) nq * 4) == 0;
    const bool same_f32 = std::memcmp(old_o.f32.data(), new_o.f32.data(), ne * 4) == 0;
    // 2. FP64 on a sample of queries (both tile kinds), every head
    double err = 0, ref_scale = 0;
    for (int64_t i = 0; i < nq; i += std::max<int64_t>(1, nq / 24) | 1) {
        const int64_t w = steps[(size_t) (i * k::kStepCount + k::kStepWidth)];
        const int32_t* sel = ids.data() + i * cap;
        for (int64_t h = 0; h < NH; ++h) {
            const int64_t kvh = h / (NH / NKV);
            std::vector<double> sco((size_t) w);
            double mx = -1e300;
            for (int64_t c = 0; c < w; ++c) {
                const int64_t cell = sel[c], row = ((int64_t) table[(size_t) (cell / PS)] * NKV + kvh) * PS + cell % PS;
                double a = 0;
                for (int64_t d = 0; d < HD; ++d)
                    a += (double) q[(size_t) ((i * NH + h) * HD + d)] * kq[(size_t) (row * HD + d)] *
                         h2f(ks[(size_t) (row * 4 + d / 64)]);
                sco[(size_t) c] = a / 16.0;
                mx = std::max(mx, sco[(size_t) c]);
            }
            double l = 0;
            for (auto& x : sco) { x = std::exp(x - mx); l += x; }
            for (int64_t d = 0; d < HD; ++d) {
                double a = 0;
                for (int64_t c = 0; c < w; ++c) {
                    const int64_t cell = sel[c], row = ((int64_t) table[(size_t) (cell / PS)] * NKV + kvh) * PS + cell % PS;
                    a += sco[(size_t) c] * vq[(size_t) (row * HD + d)] * h2f(vs[(size_t) (row * 4 + d / 64)]);
                }
                const double r = a / l;
                ref_scale = std::max(ref_scale, std::fabs(r));
                err = std::max(err, std::fabs(new_o.f32[(size_t) ((i * NH + h) * HD + d)] - r));
            }
        }
    }
    // 3. sub-batches: tiles of the same queries (offsets on the 8-query grid); with every tile split-D, any offset
    bool indep = true;
    std::vector<std::pair<int64_t, int64_t>> subs = {{8, 64}, {(nq - 16) / 8 * 8, 24}, {0, 8}, {nq / 2 / 8 * 8, 40}};
    if (allsplit) {
        const std::vector<std::pair<int64_t, int64_t>> any = {{5, 37}, {1, 1}, {3, 1}, {17, 16}, {nq - 7, 7}, {nq - 1, 1}};
        subs.insert(subs.end(), any.begin(), any.end());
    }
    for (const auto& sb : subs) {
        const int64_t at = sb.first, m = std::min<int64_t>(sb.second, nq - at);
        if (at < 0 || m <= 0) continue;
        const std::vector<float> f = f32_call(at, m);
        Out o;
        bf_call(at, m, o);
        const size_t off = (size_t) (at * NH * HD), n = (size_t) (m * NH * HD);
        const bool eq = std::memcmp(f.data(), new_o.f32.data() + off, n * 4) == 0 &&
                        std::equal(o.o16.begin(), o.o16.end(), new_o.o16.begin() + (long) off) &&
                        std::equal(o.codes.begin(), o.codes.end(), new_o.codes.begin() + (long) off) &&
                        std::memcmp(o.scales.data(), new_o.scales.data() + at, (size_t) m * 4) == 0;
        if (!eq) std::printf("  queries [%lld, %lld) as their own call differ from the chunk's\n", (long long) at,
                             (long long) (at + m));
        indep &= eq;
    }
    const bool ok_ref = err <= 1.5e-3 * ref_scale;
    const bool ok = same_bf && same_f32 && ok_ref && indep;
    std::printf("%s ctx %lld, %lld queries%s: BF16 gated + int8 rows %s old; FP32 rows %s old; vs FP64 %.3g (%.2g of "
                "scale %.3g, bound 1.5e-3); call-independent %s\n",
                ok ? "PASS" : "FAIL", (long long) ctx, (long long) nq, allsplit ? " (every tile split-D)" : "",
                same_bf ? "bitwise" : "NOT", same_f32 ? "bitwise" : "NOT", err, err / ref_scale, ref_scale,
                indep ? "yes" : "NO");
    unsetenv("BASALT_QSA_ADA_ATTN");
    cudaFree((void*) pl.k_q); cudaFree((void*) pl.v_q); cudaFree((void*) pl.k_scale); cudaFree((void*) pl.v_scale);
    cudaFree((void*) pl.page_table); cudaFree((void*) d_ids); cudaFree((void*) d_steps); cudaFree((void*) d_q);
    cudaFree((void*) d_qb); cudaFree((void*) d_qfb); cudaFree(scratch); cudaFree(d_attn); cudaFree(d_o16);
    cudaFree(d_codes); cudaFree(d_scales);
    return ok ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    const bool allsplit = argc > 1 && std::string(argv[1]) == "allsplit";
    if (allsplit) setenv("BASALT_QSA_UNION_CAP", "1", 1);   // read once, at the first call
    int fails = 0;
    fails += run(40000, 1024, allsplit);   // sparse: union tiles and split-D tiles
    fails += run(9000, 515, allsplit);     // an odd tail of queries
    fails += run(2100, 256, allsplit);     // the identity-to-sparse edge
    fails += run(1500, 400, allsplit);     // every cell
    std::printf("FAILURES: %d\n", fails);
    return fails;
}
