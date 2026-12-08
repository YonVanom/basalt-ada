// tests/kernels/ada/fp4_expert_bench.cpp - Ada port (WS-FP4): one qwen4exp prompt layer's routed experts (kA3b: hidden
// 2048, expert width 512, 256 experts, top 8) at prompt chunks of 1,024 / 2,048 / 4,096 tokens (or the lengths given),
// timed on the three routes the prompt path has:
//   - mmq in place: expert_mmq.cpp's sequence on the staged / resident walk (16-expert groups read in place through
//     mmq::point_group, q8_1 activations, gate/up, SwiGLU with the scale tails, H to q8_1, down);
//   - mmq gathered: the same with each group gathered into a group buffer first (the streamed walk);
//   - fp4 group: expert_fp4.cpp's Group::fp4_flush (tokens rounded to FP4 once, fp4::run_group per 16 experts);
//   - fp4 batch: expert_fp4.cpp's fused flat path (fp4::plan_blocks, fp4::run_batch per 128 experts).
// On sm_89 the fp4 routes run the Ada bodies of moe_fp4.cu (f16 MMA on dequantized codes). Synthetic weights (every
// code, sane scales) and a uniform random routing; us a layer and TFLOP/s (2 x rows x (1024 x 2048 + 2048 x 512)).
// Usage: fp4_expert_bench [tokens...]. A benchmark, not a test: correctness is moe_fp4_tma_test's and prefill_fp4_test's.
#include "basalt/ggml/ggml.h"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <vector>

namespace fp4 = basalt::prefill::fp4;
namespace mmq = basalt::prefill::mmq;

namespace {

constexpr int N = 2048, FF = 512, K = 8, E = 256, GROUP = 16;
constexpr size_t GU_ROW = (size_t) N / 64 * 36, D_ROW = (size_t) FF / 64 * 36;
constexpr size_t DOWN_OFF = GU_ROW * 2 * FF, TAIL_OFF = DOWN_OFF + D_ROW * N, BYTES = TAIL_OFF + 16;
constexpr size_t STRIDE = (BYTES + 255) / 256 * 256;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n) { ck(cudaMalloc(&p, std::max<size_t>(n, 256)), "malloc"); ck(cudaMemset(p, 0, std::max<size_t>(n, 256)), "memset"); }
    ~Dev() { cudaFree(p); }
    template <class T> T* as() const { return (T*) p; }
};

struct Route {
    int T = 0;
    std::vector<int32_t> cnt, off, src;   // per expert; rows grouped by expert: row -> token
    std::vector<int> order;               // experts with rows
    std::vector<int32_t> bh;              // MMQ: order's absolute bounds, then each group's relative ones
    std::vector<int32_t> bounds_all;      // every expert's bounds (E + 1)
};

Route route(int T, std::mt19937& rng) {
    Route r;
    r.T = T;
    r.cnt.assign(E, 0);
    std::vector<int32_t> ids((size_t) T * K);
    std::vector<int> perm(E);
    std::iota(perm.begin(), perm.end(), 0);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) std::swap(perm[(size_t) k], perm[(size_t) (k + rng() % (E - k))]);
        for (int k = 0; k < K; ++k) {
            ids[(size_t) t * K + k] = perm[(size_t) k];
            ++r.cnt[(size_t) perm[(size_t) k]];
        }
    }
    r.off.assign(E + 1, 0);
    for (int e = 0; e < E; ++e) r.off[(size_t) e + 1] = r.off[(size_t) e] + r.cnt[(size_t) e];
    r.bounds_all = r.off;
    std::vector<int32_t> fill(r.off.begin(), r.off.end() - 1);
    r.src.assign(ids.size(), 0);
    for (size_t i = 0; i < ids.size(); ++i) r.src[(size_t) fill[(size_t) ids[i]]++] = (int32_t) (i / K);
    for (int e = 0; e < E; ++e) if (r.cnt[(size_t) e] > 0) r.order.push_back(e);
    const size_t n = r.order.size(), ng = (n + GROUP - 1) / GROUP;
    r.bh.assign(n + 1 + ng * (GROUP + 1), 0);
    for (size_t j = 0; j < n; ++j) r.bh[j] = r.off[(size_t) r.order[j]];
    r.bh[n] = (int32_t) ids.size();
    for (size_t g = 0; g < ng; ++g)
        for (size_t i = 0; i <= GROUP; ++i)
            r.bh[n + 1 + g * (GROUP + 1) + i] = r.bh[std::min(n, g * GROUP + i)] - r.bh[g * GROUP];
    return r;
}

float time_us(cudaStream_t s, const std::function<void()>& f, int reps) {
    for (int w = 0; w < 2; ++w) f();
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

}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;
    std::vector<int> lens;
    for (int i = 1; i < argc; ++i) lens.push_back(std::atoi(argv[i]));
    if (lens.empty()) lens = {1024, 2048, 4096};
    std::mt19937 rng(1234);
    // synthetic experts: every code, scales 2^-4..2^2 (UE4M3 0x20..0x48), tails 0.01
    std::vector<uint8_t> host(STRIDE * E);
    for (int e = 0; e < E; ++e) {
        uint8_t* b = host.data() + (size_t) e * STRIDE;
        auto fill_rows = [&](uint8_t* p, size_t rows, size_t row_bytes) {
            for (size_t r = 0; r < rows; ++r)
                for (size_t blk = 0; blk < row_bytes / 36; ++blk) {
                    uint8_t* q = p + r * row_bytes + blk * 36;
                    for (int i = 0; i < 4; ++i) q[i] = (uint8_t) (0x20 + rng() % 0x28);
                    for (int i = 4; i < 36; ++i) q[i] = (uint8_t) rng();
                }
        };
        fill_rows(b, 2 * FF, GU_ROW);
        fill_rows(b + DOWN_OFF, N, D_ROW);
        const float t4[4] = {0.01f, 0.01f, 0.01f, 0.0f};
        std::memcpy(b + TAIL_OFF, t4, 16);
    }
    Dev blobs(host.size());
    ck(cudaMemcpy(blobs.p, host.data(), host.size(), cudaMemcpyHostToDevice), "blobs");
    std::vector<const uint8_t*> blob(E);
    for (int e = 0; e < E; ++e) blob[(size_t) e] = blobs.as<uint8_t>() + (size_t) e * STRIDE;
    cudaStream_t s;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    mmq::Context ctx;
    const size_t gub = mmq::matrix_bytes(GGML_TYPE_NVFP4, 2 * FF, N), db = mmq::matrix_bytes(GGML_TYPE_NVFP4, N, FF);
    std::printf("qwen4exp kA3b experts (hidden %d, ff %d, %d experts, top %d), uniform random routing\n", N, FF, E, K);
    std::printf("%7s %14s %14s %14s %14s   (us a layer / TFLOP/s)\n", "tokens", "mmq in place", "mmq gathered", "fp4 group",
                "fp4 batch");
    for (const int T : lens) {
        const Route R = route(T, rng);
        const int64_t rows = (int64_t) T * K;
        const size_t n = R.order.size();
        std::vector<float> x((size_t) T * N);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (float& v : x) v = nd(rng);
        Dev xd(x.size() * 4), srcd((size_t) rows * 4), ident((size_t) rows * 4), bh(R.bh.size() * 4);
        ck(cudaMemcpy(xd.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
        ck(cudaMemcpy(srcd.p, R.src.data(), R.src.size() * 4, cudaMemcpyHostToDevice), "src");
        ck(cudaMemcpy(bh.p, R.bh.data(), R.bh.size() * 4, cudaMemcpyHostToDevice), "bh");
        mmq::iota(ident.as<int32_t>(), rows, s);
        // MMQ buffers
        Dev xq(mmq::q8_bytes(rows, N)), gu((size_t) rows * 2 * FF * 4), h((size_t) rows * FF * 4), hq(mmq::q8_bytes(rows, FF));
        Dev dm((size_t) rows * N * 4), ptrs(3 * mmq::kGatherGroupMax * 8), sc(GROUP * 16);
        Dev ggu(GROUP * gub + 4096), gd(GROUP * db + 4096);
        auto run_mmq = [&](bool in_place) {
            mmq::quantize(xd.as<float>(), srcd.as<int32_t>(), xq.p, GGML_TYPE_NVFP4, N, N, rows, s);
            mmq::GatherGroup gg;
            for (size_t j = 0; j < n; ++j) {
                const size_t q = j % GROUP;
                gg.blob[q] = blob[(size_t) R.order[j]];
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
                mmq::Product p;
                p.w = ggu.p; p.type = GGML_TYPE_NVFP4; p.w_rows = 2 * FF; p.w_cols = N; p.expert_bytes = gub;
                p.n = ngx; p.xq = xq.p; p.bounds = bh.as<int32_t>() + j0; p.ids = ident.as<int32_t>();
                p.total_rows = rows; p.max_rows = maxr; p.dst = gu.as<float>(); p.ld_dst = 2 * FF;
                if (in_place) p.w_ptrs = (const void* const*) ptrs.p;
                ctx.run(p, s);
                mmq::swiglu(gu.as<float>() + r0 * 2 * FF, h.as<float>() + r0 * FF, nr, FF, false, s, sc.as<float>(), rel, ngx);
                mmq::quantize(h.as<float>() + r0 * FF, nullptr, hq.p, GGML_TYPE_NVFP4, FF, FF, nr, s);
                mmq::Product d;
                d.w = gd.p; d.type = GGML_TYPE_NVFP4; d.w_rows = N; d.w_cols = FF; d.expert_bytes = db;
                d.n = ngx; d.xq = hq.p; d.bounds = rel; d.ids = ident.as<int32_t>(); d.total_rows = nr;
                d.max_rows = maxr; d.dst = dm.as<float>() + r0 * N; d.ld_dst = N;
                if (in_place) d.w_ptrs = (const void* const*) ptrs.p + 2 * mmq::kGatherGroupMax;
                ctx.run(d, s);
            }
        };
        // FP4 buffers
        Dev a4x(fp4::token_bytes(T, N)), gsx((size_t) T * 4);
        Dev a4h(fp4::a4_bytes(rows, FF, E)), gsh(fp4::scale_count(rows, E) * 4), toh(64 * 4), rel(64 * 4);
        Dev hf((size_t) rows * FF * 4), h16((size_t) rows * FF * 2);
        Dev ball((E + 1) * 4), tile_off((E + 1) * 4), blk_off((E + 1) * 4), blk_gate((E + 1) * 4);
        ck(cudaMemcpy(ball.p, R.bounds_all.data(), (E + 1) * 4, cudaMemcpyHostToDevice), "bounds");
        auto run_group = [&] {
            fp4::quantize_tokens(xd.as<float>(), T, N, N, a4x.p, gsx.as<float>(), s);
            for (size_t j0 = 0; j0 < n; j0 += GROUP) {
                fp4::Group g;
                g.n = (int) std::min<size_t>(GROUP, n - j0);
                for (int i = 0; i < g.n; ++i) g.blob[i] = blob[(size_t) R.order[j0 + i]];
                g.bounds_host = R.bh.data() + j0;
                g.bounds_dev = bh.as<int32_t>() + j0;
                g.ids = srcd.as<int32_t>(); g.a4x = a4x.p; g.gsx = gsx.as<float>(); g.tokens = T;
                g.down_off = DOWN_OFF; g.tail_off = TAIL_OFF;
                g.h = hf.as<float>(); g.dm = dm.as<float>();
                g.a4h = a4h.p; g.gsh = gsh.as<float>(); g.toh = toh.as<int32_t>(); g.rel = rel.as<int32_t>();
                g.n_embd = N; g.ff = FF;
                fp4::run_group(g, rows, s);
            }
        };
        auto run_batch = [&] {
            fp4::quantize_tokens(xd.as<float>(), T, N, N, a4x.p, gsx.as<float>(), s);
            fp4::plan_blocks(ball.as<int32_t>(), E, tile_off.as<int32_t>(), blk_off.as<int32_t>(), s, blk_gate.as<int32_t>());
            for (int e0 = 0; e0 < E; e0 += fp4::kMaxBatch) {
                fp4::Batch b;
                b.n = std::min(fp4::kMaxBatch, E - e0);
                for (int i = 0; i < b.n; ++i) b.blob[i] = blob[(size_t) (e0 + i)];
                b.bounds = ball.as<int32_t>() + e0; b.tile_off = tile_off.as<int32_t>() + e0;
                b.blk_off = blk_off.as<int32_t>() + e0; b.blk_gate = blk_gate.as<int32_t>() + e0;
                b.ids = srcd.as<int32_t>(); b.a4x = a4x.p; b.gsx = gsx.as<float>(); b.tokens = T; b.total_rows = rows;
                b.down_off = DOWN_OFF; b.tail_off = TAIL_OFF; b.h_bf16 = h16.as<uint16_t>(); b.a4h = a4h.p;
                b.gsh = gsh.as<float>(); b.dm = dm.as<float>(); b.n_embd = N; b.ff = FF;
                fp4::run_batch(b, s);
            }
        };
        const int reps = 10;
        const double flop = 2.0 * (double) rows * (2.0 * FF * N + (double) N * FF);
        const float t_ip = time_us(s, [&] { run_mmq(true); }, reps);
        const float t_ga = time_us(s, [&] { run_mmq(false); }, reps);
        const float t_fg = time_us(s, run_group, reps);
        const float t_fb = time_us(s, run_batch, reps);
        ck(cudaStreamSynchronize(s), "bench");
        auto cell = [&](float us) { std::printf(" %7.0f / %4.1f", us, flop / us * 1e-6); };
        std::printf("%7d", T);
        cell(t_ip); cell(t_ga); cell(t_fg); cell(t_fb);
        std::printf("\n");
    }
    cudaStreamDestroy(s);
    return 0;
}
