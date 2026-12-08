// tests/kernels/ada/qsa_attn_bench.cpp - WS-ATTN microbenchmark (not a test): the qwen4exp prompt attention of one QSA
// layer and one prompt chunk at the engine's shapes, on the RTX 4090.
//
// The chunk is the last T queries of a context of `ctx` cells (positions ctx - T .. ctx - 1), int8 KV (--kv int8) with
// random codes and scales in pages of 4 cells, BF16 queries and gate halves, the o-projection's int8 plane bound (the
// engine's call: qsa_prompt_attn_union_bf16, src/models/qwen4exp/prefill/qsa.cpp). Two parts, timed separately:
//   select: qsa_block_scores_bf16 + qsa_block_topk_part over the chunk in windows of `win` queries (random indexer keys
//           and queries: the chunk's selections are then nearly independent from one query to the next), and in the
//           same windows the WS-SEL path (qsa_pooled_bf16 once, then qsa_block_scores_bf16_groups +
//           qsa_block_topk_groups a window), old and new alternating each rep, their ids compared. QSA_BENCH_WIN=n sets
//           the window; BASALT_BENCH_K16=0 stages the new scorer's keys from FP32 (no BF16 copy);
//   attn:   qsa_prompt_attn_union_bf16 on selections of a chosen shape:
//             drift   the tail block, a recent window of 64 blocks, and 449 older blocks of which a fraction `drift`
//                     (default 3%) is replaced from one query to the next (neighbours share most of their cells);
//             random  the select part's own ids (random keys: neighbours share almost nothing but the tail block);
//             local   the 513 most recent blocks (every tile's union within the cap).
// The attention runs old and new interleaved (BASALT_QSA_ADA_ATTN=old / new, read at each call), median of `reps` runs.
// Usage: qsa_attn_bench [ctx,ctx,...=32768,131072,524288,1048576] [T=16384] [reps=7] [sel=drift|random|local|all]
//                       [parts=select,attn] [drift=0.03]
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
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
uint16_t bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct Gpu {   // device buffers, freed at exit of the context's run
    std::vector<void*> p;
    template <typename T> T* take(size_t n) {
        void* d = nullptr;
        ck(cudaMalloc(&d, n * sizeof(T) + 256), "malloc");
        p.push_back(d);
        return (T*) d;
    }
    ~Gpu() {
        for (void* d : p) cudaFree(d);
    }
};

// random fill on the device (a host vector of a GiB takes too long)
void fill_random(void* d, size_t bytes, uint32_t seed) {
    std::vector<uint32_t> h((bytes + 3) / 4);
    std::mt19937 r(seed);
    for (auto& x : h) x = r();
    ck(cudaMemcpy(d, h.data(), bytes, cudaMemcpyHostToDevice), "fill");
}

int run_ctx(int64_t ctx, int64_t T, int reps, const std::vector<std::string>& sels, bool do_select, bool do_attn,
            double drift) {
    k::QsaShapes s = k::qsa_real_shapes();
    s.n_head = 16;   // Qwen4-35B-A3B: 16 query heads over 2 KV heads
    const int64_t NH = s.n_head, NKV = s.n_head_kv, HD = s.head_dim, PS = s.page_size;
    const int64_t pages = (ctx + PS - 1) / PS, rows = pages * NKV * PS;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int64_t max_blocks = ctx / s.idx_block + 2;
    if (T > ctx) T = ctx;
    Gpu g;
    std::mt19937 rng((uint32_t) (ctx * 7 + T));
    // steps of positions ctx - T .. ctx - 1
    std::vector<int32_t> steps((size_t) (T * k::kStepCount));
    for (int64_t i = 0; i < T; ++i) {
        const int64_t pos = ctx - T + i, nkv = pos + 1;
        int32_t* st = steps.data() + i * k::kStepCount;
        st[k::kStepPos] = (int32_t) pos;
        st[k::kStepNKv] = (int32_t) nkv;
        st[k::kStepNBid] = (int32_t) (nkv / s.idx_block);
        st[k::kStepWidth] = (int32_t) k::qsa_selection_width(nkv, s);
    }
    const int32_t* d_steps = up(steps);
    int32_t* d_sel_ids = g.take<int32_t>((size_t) (T * cap));
    std::printf("ctx %lld, chunk %lld queries (positions %lld .. %lld)\n", (long long) ctx, (long long) T,
                (long long) (ctx - T), (long long) (ctx - 1));
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    auto time_ms = [&](auto&& fn) {
        cudaEventRecord(e0);
        fn();
        cudaEventRecord(e1);
        ck(cudaEventSynchronize(e1), "time");
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        return (double) ms;
    };

    // ---- select: the indexer's scores and top-k, in windows as the prompt path runs them ----
    if (do_select || std::find(sels.begin(), sels.end(), "random") != sels.end()) {
        const int64_t D = s.idx_dim, H = s.idx_n_head;
        float* pooled = g.take<float>((size_t) (max_blocks * D));
        float* dead = g.take<float>((size_t) D);
        float* q_idx = g.take<float>((size_t) (T * H * D));
        {
            std::normal_distribution<float> nd(0.f, 1.f);
            std::vector<float> h((size_t) (max_blocks * D));
            for (auto& x : h) x = nd(rng);
            ck(cudaMemcpy(pooled, h.data(), h.size() * 4, cudaMemcpyHostToDevice), "up");
            ck(cudaMemcpy(dead, h.data(), D * 4, cudaMemcpyHostToDevice), "up");
            h.resize((size_t) (T * H * D));
            for (auto& x : h) x = nd(rng);
            ck(cudaMemcpy(q_idx, h.data(), h.size() * 4, cudaMemcpyHostToDevice), "up");
        }
        // the window: up to 4096 queries whose scores fit 1 GiB (the engine's region bounds it the same way)
        const int64_t nbid_last = steps[(size_t) ((T - 1) * k::kStepCount + k::kStepNBid)];
        const int64_t cols = std::min<int64_t>(max_blocks, (nbid_last + 2 + 63) / 64 * 64);
        int64_t win = 4096;
        while (win > 256 && (uint64_t) win * (uint64_t) cols * 4 > (1ull << 30)) win /= 2;
        if (const char* w = std::getenv("QSA_BENCH_WIN")) win = std::atoll(w);
        // the Ada path (WS-SEL: qsa_block_scores_bf16_groups + qsa_block_topk_groups) in the same windows, rows of a
        // multiple of 64 blocks and the group keys behind them; old and new alternate, their ids compared
        const int64_t gstride = (cols + 63) / 64 * 64;
        float* scores = g.take<float>((size_t) (win * gstride));
        uint32_t* groups = g.take<uint32_t>(k::qsa_block_groups_bytes(win, gstride) / 4 + 1);
        int32_t* ids_new = g.take<int32_t>((size_t) (T * cap));
        // the keys rounded to BF16 once a chunk (timed with the scores; BASALT_BENCH_K16=0: staged from FP32)
        uint16_t* keys16 = g.take<uint16_t>(k::qsa_pooled_bf16_bytes(nbid_last) / 2 + 8);
        const bool k16 = !(std::getenv("BASALT_BENCH_K16") && std::getenv("BASALT_BENCH_K16")[0] == '0');
        const uint64_t part_bytes = k::qsa_block_topk_part_scratch_bytes(win, cols);
        void* part = part_bytes ? (void*) g.take<uint8_t>(part_bytes) : nullptr;
        std::vector<double> t_sc, t_tk, t_nsc, t_ntk;
        for (int r = 0; r < reps + 1; ++r) {
            double sc_ms = 0, tk_ms = 0, nsc_ms = 0, ntk_ms = 0;
            for (int64_t t0 = 0; t0 < T; t0 += win) {
                const int64_t nb = std::min(win, T - t0);
                const int32_t* st0 = d_steps + t0 * k::kStepCount;
                const int64_t active = steps[(size_t) ((t0 + nb - 1) * k::kStepCount + k::kStepNBid)] + 1;
                sc_ms += time_ms([&] {
                    if (!k::qsa_block_scores_bf16(pooled, D, dead, q_idx + t0 * H * D, st0, nb, cols, s, scores, nullptr,
                                                  active)) {
                        std::fprintf(stderr, "qsa_block_scores_bf16 refused\n");
                        std::exit(2);
                    }
                });
                tk_ms += time_ms([&] {
                    if (!k::qsa_block_topk_part(scores, st0, nb, cols, cap, s, d_sel_ids + t0 * cap, part, part_bytes,
                                                nullptr, active)) {
                        std::fprintf(stderr, "qsa_block_topk_part refused\n");
                        std::exit(2);
                    }
                });
            }
            if (k16)
                nsc_ms += time_ms([&] {
                    if (!k::qsa_pooled_bf16(pooled, D, nbid_last, s, keys16, nullptr)) std::exit(2);
                });
            for (int64_t t0 = 0; t0 < T; t0 += win) {
                const int64_t nb = std::min(win, T - t0);
                const int32_t* st0 = d_steps + t0 * k::kStepCount;
                const int64_t active = steps[(size_t) ((t0 + nb - 1) * k::kStepCount + k::kStepNBid)] + 1;
                nsc_ms += time_ms([&] {
                    if (!k::qsa_block_scores_bf16_groups(pooled, D, k16 ? keys16 : nullptr, q_idx + t0 * H * D, st0, nb,
                                                         gstride, s, scores, groups, nullptr, active)) {
                        std::fprintf(stderr, "qsa_block_scores_bf16_groups refused\n");
                        std::exit(2);
                    }
                });
                ntk_ms += time_ms([&] {
                    if (!k::qsa_block_topk_groups(scores, groups, st0, nb, gstride, cap, s, ids_new + t0 * cap, nullptr,
                                                  active)) {
                        std::fprintf(stderr, "qsa_block_topk_groups refused\n");
                        std::exit(2);
                    }
                });
            }
            if (r == 0) continue;   // warm-up
            t_sc.push_back(sc_ms);
            t_tk.push_back(tk_ms);
            t_nsc.push_back(nsc_ms);
            t_ntk.push_back(ntk_ms);
        }
        std::vector<int32_t> a((size_t) (T * cap)), b(a.size());
        ck(cudaMemcpy(a.data(), d_sel_ids, a.size() * 4, cudaMemcpyDeviceToHost), "down");
        ck(cudaMemcpy(b.data(), ids_new, b.size() * 4, cudaMemcpyDeviceToHost), "down");
        int64_t differ = 0;
        for (int64_t i = 0; i < T; ++i) {
            const int64_t w = steps[(size_t) (i * k::kStepCount + k::kStepWidth)];
            differ += std::memcmp(a.data() + i * cap, b.data() + i * cap, (size_t) w * 4) != 0;
        }
        if (do_select) {
            const double o = median(t_sc) + median(t_tk), n = median(t_nsc) + median(t_ntk);
            std::printf("  select old: block_scores_bf16 %.3f ms + topk_part %.3f ms = %.3f ms per chunk (windows of "
                        "%lld, %lld columns)\n", median(t_sc), median(t_tk), o, (long long) win, (long long) cols);
            std::printf("  select new: scores_groups %.3f ms + topk_groups %.3f ms = %.3f ms per chunk (%.2fx); ids of "
                        "%lld queries differ\n", median(t_nsc), median(t_ntk), n, o / n, (long long) differ);
        }
    }
    if (!do_attn) return 0;

    // ---- attention ----
    int8_t* kq = g.take<int8_t>((size_t) (rows * HD));
    int8_t* vq = g.take<int8_t>((size_t) (rows * HD));
    uint16_t* ks = g.take<uint16_t>((size_t) (rows * 4));
    uint16_t* vs = g.take<uint16_t>((size_t) (rows * 4));
    fill_random(kq, (size_t) (rows * HD), 11);
    fill_random(vq, (size_t) (rows * HD), 12);
    {
        std::uniform_real_distribution<float> sc(0.005f, 0.03f);
        std::vector<uint16_t> h((size_t) (rows * 4));
        for (auto& x : h) {   // FP16 bits of the scale
            const float f = sc(rng);
            uint32_t u;
            std::memcpy(&u, &f, 4);
            const int e = (int) ((u >> 23) & 0xff) - 127 + 15;
            x = (uint16_t) ((e << 10) | ((u >> 13) & 0x3ff));
        }
        ck(cudaMemcpy(ks, h.data(), h.size() * 2, cudaMemcpyHostToDevice), "up");
        for (auto& x : h) x ^= 0x0001;
        ck(cudaMemcpy(vs, h.data(), h.size() * 2, cudaMemcpyHostToDevice), "up");
    }
    std::vector<int32_t> table((size_t) pages);
    for (int64_t i = 0; i < pages; ++i) table[(size_t) i] = (int32_t) i;
    k::QsaAttnPools pl;
    pl.k_q = kq; pl.v_q = vq; pl.k_scale = ks; pl.v_scale = vs;
    pl.page_table = up(table);
    std::vector<uint16_t> hq((size_t) (T * NH * HD)), hqf((size_t) (T * NH * 2 * HD));
    {
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& x : hq) x = bf16(2.0f * nd(rng));
        for (auto& x : hqf) x = bf16(3.0f * nd(rng));
    }
    const uint16_t* d_q = up(hq);
    const uint16_t* d_qf = up(hqf);
    uint16_t* out16 = g.take<uint16_t>((size_t) (T * NH * HD));
    int8_t* codes = g.take<int8_t>((size_t) (T * NH * HD));
    float* qsc = g.take<float>((size_t) T);
    const uint64_t scratch_bytes = k::qsa_prompt_union_scratch_bytes(T);
    void* scratch = g.take<uint8_t>(scratch_bytes);
    int32_t* d_ids = g.take<int32_t>((size_t) (T * cap));
    std::vector<int32_t> ids((size_t) (T * cap));
    for (const std::string& sel : sels) {
        if (sel == "random") {
            ck(cudaMemcpy(ids.data(), d_sel_ids, ids.size() * 4, cudaMemcpyDeviceToHost), "down");
        } else {
            // the selection a block at a time: the tail block's cells (always in), then complete blocks ascending
            std::vector<int32_t> old;
            std::vector<char> in_old;
            for (int64_t i = 0; i < T; ++i) {
                const int32_t* st = steps.data() + i * k::kStepCount;
                const int64_t nkv = st[k::kStepNKv], nbid = st[k::kStepNBid], w = st[k::kStepWidth];
                int32_t* out = ids.data() + i * cap;
                if (nkv <= w) {
                    for (int64_t c = 0; c < nkv; ++c) out[c] = (int32_t) c;
                    continue;
                }
                const int64_t tail = nkv % 4, nblk = (w - tail + 3) / 4;   // complete blocks taken (the last maybe in part)
                std::vector<int32_t> blocks;
                const int64_t recent = sel == "local" ? nblk : std::min<int64_t>(64, nblk);
                for (int64_t b = nbid - recent; b < nbid; ++b) blocks.push_back((int32_t) b);
                // the older set holds 449 blocks (513 - 64); a query taking 512 complete blocks uses its first 448
                const int64_t older = nblk - recent, pool = nbid - recent, held = sel == "local" ? 0 : 449;
                if (older > 0) {
                    std::uniform_int_distribution<int64_t> any(0, pool - 1), pick(0, held - 1);
                    if ((int64_t) in_old.size() < nbid + 1) in_old.resize((size_t) (nbid + 1), 0);
                    auto fresh = [&]() {   // an older block not in the set
                        for (;;) {
                            const int32_t b = (int32_t) any(rng);
                            if (!in_old[(size_t) b]) return b;
                        }
                    };
                    // the older set: drawn once, then a fraction replaced per query; a block that fell into the recent
                    // window is replaced too
                    if ((int64_t) old.size() != held) {
                        for (int32_t b : old) in_old[(size_t) b] = 0;
                        old.clear();
                        while ((int64_t) old.size() < held) {
                            const int32_t b = fresh();
                            in_old[(size_t) b] = 1;
                            old.push_back(b);
                        }
                    } else {
                        const int64_t swaps = (int64_t) (drift * (double) held + 0.5);
                        for (int64_t r = 0; r < swaps; ++r) {
                            const int32_t b = fresh();
                            int32_t& slot = old[(size_t) pick(rng)];
                            in_old[(size_t) slot] = 0;
                            slot = b;
                            in_old[(size_t) b] = 1;
                        }
                        for (auto& b : old)
                            if (b >= pool) {
                                in_old[(size_t) b] = 0;
                                b = fresh();
                                in_old[(size_t) b] = 1;
                            }
                    }
                    blocks.insert(blocks.end(), old.begin(), old.begin() + older);
                }
                std::sort(blocks.begin(), blocks.end());
                // the cells: the complete blocks' (the last one only in part), then the tail's, ascending
                int64_t n = 0;
                for (int32_t b : blocks)
                    for (int c = 0; c < 4 && n < w - tail; ++c) out[n++] = b * 4 + c;
                for (int64_t c = 0; c < tail; ++c) out[n++] = (int32_t) (nbid * 4 + c);
                std::sort(out, out + n);
            }
        }
        // the union of each 8-query tile in blocks: how many tiles pass the 1,280-block cap (split-D)
        int64_t tiles = 0, wide = 0;
        double ublk = 0;
        for (int64_t t0 = 0; t0 < T; t0 += 8, ++tiles) {
            std::vector<int32_t> u;
            for (int64_t i = t0; i < std::min(T, t0 + 8); ++i) {
                const int64_t w = steps[(size_t) (i * k::kStepCount + k::kStepWidth)];
                for (int64_t c = 0; c < w; ++c) u.push_back(ids[(size_t) (i * cap + c)] >> 2);
            }
            std::sort(u.begin(), u.end());
            const int64_t n = std::unique(u.begin(), u.end()) - u.begin();
            ublk += (double) n;
            wide += n > 1280;
        }
        ck(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "up");
        auto call = [&] {
            if (!k::qsa_prompt_attn_union_bf16(d_q, pl, d_ids, d_steps, cap, s, d_qf, out16, T, scratch, scratch_bytes,
                                               nullptr, codes, qsc)) {
                std::fprintf(stderr, "qsa_prompt_attn_union_bf16 refused\n");
                std::exit(2);
            }
        };
        std::vector<double> t_old, t_new;
        std::vector<uint16_t> o_old(hq.size()), o_new(hq.size());
        std::vector<int8_t> c_old(hq.size()), c_new(hq.size());
        for (int r = 0; r < reps + 1; ++r) {
            for (int which = 0; which < 2; ++which) {
                setenv("BASALT_QSA_ADA_ATTN", which ? "new" : "old", 1);
                const double ms = time_ms(call);
                if (r == 0) {   // warm-up: keep the outputs
                    ck(cudaMemcpy((which ? o_new : o_old).data(), out16, hq.size() * 2, cudaMemcpyDeviceToHost), "down");
                    ck(cudaMemcpy((which ? c_new : c_old).data(), codes, hq.size(), cudaMemcpyDeviceToHost), "down");
                    continue;
                }
                (which ? t_new : t_old).push_back(ms);
            }
        }
        unsetenv("BASALT_QSA_ADA_ATTN");
        const bool same = o_old == o_new && c_old == c_new;
        std::printf("  attn %-6s: %lld of %lld tiles past the union cap (union %.0f blocks a tile); old %.3f ms, new "
                    "%.3f ms per chunk (%.2fx); outputs %s\n",
                    sel.c_str(), (long long) wide, (long long) tiles, ublk / (double) tiles, median(t_old),
                    median(t_new), median(t_old) / median(t_new), same ? "bitwise equal" : "DIFFER");
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return 0;
}

std::vector<std::string> split(const std::string& a) {
    std::vector<std::string> v;
    size_t at = 0;
    while (at <= a.size()) {
        const size_t c = a.find(',', at);
        v.push_back(a.substr(at, c == std::string::npos ? std::string::npos : c - at));
        if (c == std::string::npos) break;
        at = c + 1;
    }
    return v;
}
}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device\n");
        return 77;
    }
    const std::vector<std::string> ctxs = split(argc > 1 ? argv[1] : "32768,131072,524288,1048576");
    const int64_t T = argc > 2 ? std::atoll(argv[2]) : 16384;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 7;
    std::string sel = argc > 4 ? argv[4] : "all";
    if (sel == "all") sel = "drift,random,local";
    const std::vector<std::string> parts = split(argc > 5 ? argv[5] : "select,attn");
    const double drift = argc > 6 ? std::atof(argv[6]) : 0.03;
    const bool do_select = std::find(parts.begin(), parts.end(), "select") != parts.end();
    const bool do_attn = std::find(parts.begin(), parts.end(), "attn") != parts.end();
    for (const auto& c : ctxs) run_ctx(std::atoll(c.c_str()), T, reps, split(sel), do_select, do_attn, drift);
    return 0;
}
