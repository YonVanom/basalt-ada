// tests/kernels/ada/qsa_sel_ada_parity.cpp - WS-SEL (Ada, sm_89): the prompt path's block selection through group keys
// (qsa_block_scores_bf16_groups + qsa_block_topk_groups) against the path it replaces (qsa_block_scores_bf16 +
// qsa_block_topk_part), bit for bit, at the engine's shapes (4 indexer heads of 128, blocks of 4 cells, top 2,048
// cells), and against the single-CTA reference top-k (qsa_block_topk_ref) on the same scores.
//
// Every case is a prompt chunk of T consecutive queries ending at a context of `ctx` cells, scored and selected in
// windows as src/models/qwen4exp/prefill/qsa.cpp runs them (the old path over the whole chunk at its own row stride,
// the new one in windows of a different size and stride). Checked:
//   - the selected cells of every query (every one of the `cap` slots, from a common sentinel): new == old == ref;
//   - the score rows below each query's n_bid: new == old, bitwise;
// with the keys staged from FP32 and from the BF16 copy (qsa_pooled_bf16)
//   - the group maxima: each written one equals the largest score's order bits of its group on the host (old rows).
// Data: random normal keys and queries; scores with many exact zeros (relu of negative products: ties broken by the
// block index only); pooled keys repeated in runs (exact ties of nonzero scores); every key the same (every score
// equal); a recency-biased pattern (the best blocks clustered); chunks that start at position 0 (queries whose
// selection is the identity) and odd sizes, and contexts at each level's edges (4,352 blocks, 8 x 4,352, 64 x 4,352
// is past 1M) up to 1M cells.
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"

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
int failures = 0;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
struct Buf {
    void* p = nullptr;
    explicit Buf(size_t bytes) { ck(cudaMalloc(&p, bytes + 256), "malloc"); }
    ~Buf() { cudaFree(p); }
    template <typename T> T* as() const { return (T*) p; }
};
uint32_t order_bits(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    uint32_t b;
    std::memcpy(&b, &v, 4);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

enum class Data { Random, Zeros, Runs, Same, Recent };
const char* name_of(Data d) {
    switch (d) {
        case Data::Random: return "random";
        case Data::Zeros: return "zeros";
        case Data::Runs: return "runs";
        case Data::Same: return "same";
        case Data::Recent: return "recent";
    }
    return "?";
}

// one chunk: T queries ending at ctx (positions ctx - T .. ctx - 1); new path in windows of `win` queries
void run_case(int64_t ctx, int64_t T, Data data, int64_t win, int64_t pooled_stride, bool check_groups, bool k16) {
    k::QsaShapes s = k::qsa_real_shapes();
    s.n_head = 16;
    const int64_t D = s.idx_dim, H = s.idx_n_head;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int64_t max_blocks = ctx / s.idx_block + 2;
    if (T > ctx) T = ctx;
    std::mt19937 rng((uint32_t) (ctx * 31 + T * 7 + (int) data));
    std::vector<int32_t> steps((size_t) (T * k::kStepCount));
    for (int64_t i = 0; i < T; ++i) {
        const int64_t pos = ctx - T + i, nkv = pos + 1;
        int32_t* st = steps.data() + i * k::kStepCount;
        st[k::kStepPos] = (int32_t) pos;
        st[k::kStepNKv] = (int32_t) nkv;
        st[k::kStepNBid] = (int32_t) (nkv / s.idx_block);
        st[k::kStepWidth] = (int32_t) k::qsa_selection_width(nkv, s);
    }
    // keys and queries
    std::vector<float> pooled((size_t) (max_blocks * pooled_stride), 0.f), q((size_t) (T * H * D));
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int64_t b = 0; b < max_blocks; ++b) {
        float* row = pooled.data() + b * pooled_stride;
        for (int64_t d = 0; d < D; ++d) {
            float v = nd(rng);
            switch (data) {
                case Data::Runs:   // runs of up to 13 equal keys
                    if (b % 13 != 0) v = pooled[(size_t) ((b - 1) * pooled_stride + d)];
                    break;
                case Data::Same: v = (float) ((d * 37) % 11 - 5) * 0.25f; break;
                case Data::Recent: v += 0.002f * (float) b / (float) (max_blocks) * (float) ((d & 1) ? 1 : -1) * 40.f; break;
                default: break;
            }
            row[d] = v;
        }
    }
    for (int64_t i = 0; i < T; ++i)
        for (int64_t h = 0; h < H; ++h)
            for (int64_t d = 0; d < D; ++d) {
                float v = nd(rng);
                if (data == Data::Zeros) v = -std::fabs(v) * 0.5f + (d < 2 ? 0.3f : 0.f);   // most products negative
                if (data == Data::Same) v = (float) ((d * 5 + h) % 7 - 3) * 0.5f;
                if (data == Data::Recent) v += (d & 1) ? 0.5f : -0.5f;
                q[(size_t) ((i * H + h) * D + d)] = v;
            }
    Buf d_pooled(pooled.size() * 4), d_dead(D * 4), d_q(q.size() * 4), d_steps(steps.size() * 4);
    ck(cudaMemcpy(d_pooled.p, pooled.data(), pooled.size() * 4, cudaMemcpyHostToDevice), "up");
    ck(cudaMemcpy(d_dead.p, pooled.data(), D * 4, cudaMemcpyHostToDevice), "up");
    ck(cudaMemcpy(d_q.p, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "up");
    ck(cudaMemcpy(d_steps.p, steps.data(), steps.size() * 4, cudaMemcpyHostToDevice), "up");
    const int64_t nbid_last = steps[(size_t) ((T - 1) * k::kStepCount + k::kStepNBid)];
    const int64_t active = nbid_last + 1;
    // old: the whole chunk at once, rows of `cols` (as the engine's narrow windows), the partitioned select
    const int64_t cols = std::min<int64_t>(max_blocks, (nbid_last + 2 + 63) / 64 * 64);
    Buf sc_old((size_t) (T * cols) * 4);
    ck(cudaMemset(sc_old.p, 0xff, (size_t) (T * cols) * 4), "memset");
    const uint64_t part_bytes = k::qsa_block_topk_part_scratch_bytes(T, cols);
    Buf part(part_bytes + 16);
    Buf ids_old((size_t) (T * cap) * 4), ids_new((size_t) (T * cap) * 4), ids_ref((size_t) (T * cap) * 4);
    for (Buf* b : {&ids_old, &ids_new, &ids_ref}) ck(cudaMemset(b->p, 0xa5, (size_t) (T * cap) * 4), "memset");
    if (!k::qsa_block_scores_bf16(d_pooled.as<float>(), pooled_stride, d_dead.as<float>(), d_q.as<float>(),
                                  d_steps.as<int32_t>(), T, cols, s, sc_old.as<float>(), nullptr, active) ||
        !k::qsa_block_topk_part(sc_old.as<float>(), d_steps.as<int32_t>(), T, cols, cap, s, ids_old.as<int32_t>(),
                                part.p, part_bytes, nullptr, active)) {
        std::printf("FAIL %s ctx %lld: the old path refused\n", name_of(data), (long long) ctx);
        ++failures;
        return;
    }
    k::qsa_block_topk_ref(sc_old.as<float>(), d_steps.as<int32_t>(), T, cols, cap, s, ids_ref.as<int32_t>(), nullptr);
    // new: windows of `win` queries at a stride of a multiple of 64 (one more stage than needed: rows wider than the
    // context, as when a window's rows are sized for a later window)
    const int64_t stride = (nbid_last + 2 + 63) / 64 * 64 + 64;
    Buf sc_new((size_t) (win * stride) * 4);
    // k16: the keys rounded to BF16 once (qsa_pooled_bf16) for every window, as the prompt path runs it
    Buf keys16(k::qsa_pooled_bf16_bytes(nbid_last) + 16);
    if (k16 && !k::qsa_pooled_bf16(d_pooled.as<float>(), pooled_stride, nbid_last, s, keys16.as<uint16_t>(), nullptr)) {
        std::printf("FAIL %s ctx %lld: qsa_pooled_bf16 refused\n", name_of(data), (long long) ctx);
        ++failures;
        return;
    }
    Buf groups(k::qsa_block_groups_bytes(win, stride));
    std::vector<float> rows_new((size_t) (T * cols), 0.f);
    std::vector<uint32_t> g_new;
    bool refused = false;
    int64_t group_mismatch = 0, groups_checked = 0;
    std::vector<float> rows_old;
    if (check_groups) {
        rows_old.resize((size_t) (T * cols));
        ck(cudaMemcpy(rows_old.data(), sc_old.p, rows_old.size() * 4, cudaMemcpyDeviceToHost), "down");
    }
    for (int64_t t0 = 0; t0 < T; t0 += win) {
        const int64_t nb = std::min(win, T - t0);
        const int32_t* st0 = d_steps.as<int32_t>() + t0 * k::kStepCount;
        const int64_t act = steps[(size_t) ((t0 + nb - 1) * k::kStepCount + k::kStepNBid)] + 1;
        ck(cudaMemset(sc_new.p, 0x7f, (size_t) (win * stride) * 4), "memset");
        ck(cudaMemset(groups.p, 0, k::qsa_block_groups_bytes(win, stride)), "memset");
        if (!k::qsa_block_scores_bf16_groups(d_pooled.as<float>(), pooled_stride, k16 ? keys16.as<uint16_t>() : nullptr,
                                             d_q.as<float>() + t0 * H * D, st0, nb, stride, s, sc_new.as<float>(),
                                             groups.as<uint32_t>(), nullptr, act) ||
            !k::qsa_block_topk_groups(sc_new.as<float>(), groups.as<uint32_t>(), st0, nb, stride, cap, s,
                                      ids_new.as<int32_t>() + t0 * cap, nullptr, act)) {
            refused = true;
            break;
        }
        // the rows below n_bid, and the group keys
        std::vector<float> w((size_t) (nb * stride));
        ck(cudaMemcpy(w.data(), sc_new.p, w.size() * 4, cudaMemcpyDeviceToHost), "down");
        for (int64_t i = 0; i < nb; ++i) {
            const int64_t nbid = steps[(size_t) ((t0 + i) * k::kStepCount + k::kStepNBid)];
            std::memcpy(rows_new.data() + (t0 + i) * cols, w.data() + i * stride, (size_t) nbid * 4);
        }
        if (check_groups) {
            g_new.resize(k::qsa_block_groups_bytes(nb, stride) / 4);
            ck(cudaMemcpy(g_new.data(), groups.p, g_new.size() * 4, cudaMemcpyDeviceToHost), "down");
            const uint32_t* g8 = g_new.data();
            const uint32_t* g64 = g_new.data() + nb * (stride / 8);
            for (int64_t i = 0; i < nb; ++i) {
                const int64_t nbid = steps[(size_t) ((t0 + i) * k::kStepCount + k::kStepNBid)];
                const float* r = rows_old.data() + (t0 + i) * cols;
                for (int64_t g = 0; g < (nbid + 63) / 64; ++g) {
                    uint32_t m64 = 0;
                    for (int64_t s8 = g * 8; s8 < std::min<int64_t>(g * 8 + 8, (nbid + 7) / 8); ++s8) {
                        uint32_t m8 = 0;
                        for (int64_t b = s8 * 8; b < std::min<int64_t>(s8 * 8 + 8, nbid); ++b)
                            m8 = std::max(m8, order_bits(r[b]));
                        group_mismatch += g8[i * (stride / 8) + s8] != m8;
                        ++groups_checked;
                        m64 = std::max(m64, m8);
                    }
                    group_mismatch += g64[i * (stride / 64) + g] != m64;
                    ++groups_checked;
                }
            }
        }
    }
    if (refused) {
        std::printf("FAIL %s ctx %lld: the new path refused\n", name_of(data), (long long) ctx);
        ++failures;
        return;
    }
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<int32_t> a((size_t) (T * cap)), b(a.size()), r(a.size());
    ck(cudaMemcpy(a.data(), ids_old.p, a.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(b.data(), ids_new.p, b.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(r.data(), ids_ref.p, r.size() * 4, cudaMemcpyDeviceToHost), "down");
    if (rows_old.empty()) {
        rows_old.resize((size_t) (T * cols));
        ck(cudaMemcpy(rows_old.data(), sc_old.p, rows_old.size() * 4, cudaMemcpyDeviceToHost), "down");
    }
    int64_t id_diff = 0, ref_diff = 0, row_diff = 0, first_bad = -1;
    for (int64_t i = 0; i < T; ++i) {
        bool bad = false;
        for (int64_t c = 0; c < cap; ++c) {
            const size_t at = (size_t) (i * cap + c);
            if (a[at] != b[at]) { ++id_diff; bad = true; }
            if (a[at] != r[at]) ++ref_diff;
        }
        if (bad && first_bad < 0) first_bad = i;
        const int64_t nbid = steps[(size_t) (i * k::kStepCount + k::kStepNBid)];
        if (std::memcmp(rows_old.data() + i * cols, rows_new.data() + i * cols, (size_t) nbid * 4) != 0) ++row_diff;
    }
    // how many queries take each level (the new path's start)
    int64_t lv[4] = {0, 0, 0, 0};
    for (int64_t i = 0; i < T; ++i) {
        const int32_t* st = steps.data() + i * k::kStepCount;
        const int64_t nbid = st[k::kStepNBid];
        lv[st[k::kStepNKv] <= st[k::kStepWidth] ? 3 : nbid <= 4352 ? 0 : (nbid + 7) / 8 <= 4352 ? 1 : 2]++;
    }
    const bool ok = id_diff == 0 && ref_diff == 0 && row_diff == 0 && group_mismatch == 0;
    std::printf("%s %-6s %s ctx %8lld T %5lld win %4lld stride %3lld: ids %lld differ (old vs ref %lld), rows %lld "
                "differ, groups %lld of %lld differ; queries identity %lld / level0 %lld / level1 %lld / level2 %lld\n",
                ok ? "PASS" : "FAIL", name_of(data), k16 ? "bf16 keys" : "fp32 keys", (long long) ctx, (long long) T, (long long) win,
                (long long) pooled_stride, (long long) id_diff, (long long) ref_diff, (long long) row_diff,
                (long long) group_mismatch, (long long) groups_checked, (long long) lv[3], (long long) lv[0],
                (long long) lv[1], (long long) lv[2]);
    if (!ok) {
        ++failures;
        if (first_bad >= 0) std::printf("  first differing query %lld\n", (long long) first_bad);
    }
}
}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device\n");
        return 77;
    }
    const bool quick = argc > 1 && std::string(argv[1]) == "quick";
    // contexts at the levels' edges: level 0 up to 4,352 blocks (17,408 cells), level 1 up to 8 x 4,352 blocks
    // (139,264 cells), level 2 beyond; a chunk from position 0 (identity selections first)
    for (bool k16 : {false, true})
        for (Data d : {Data::Random, Data::Zeros, Data::Runs, Data::Same, Data::Recent}) {
            run_case(3000, 3000, d, 256, 128, true, k16);           // from 0: identity, then the first selections
            run_case(17408 + 7, 700, d, 96, 128, true, k16);        // across 4,352 blocks (levels 0 and 1)
            run_case(139264 + 41, 333, d, 160, 256, true, k16);     // across 8 x 4,352 blocks (levels 1 and 2)
            if (!quick) run_case(40000, 4097, d, 1024, 128, false, k16);
        }
    run_case(8192, 8192, Data::Random, 4096, 128, true, true);
    run_case(16411, 1, Data::Random, 32, 128, true, true);
    run_case(262147, 1001, Data::Random, 512, 128, false, false);
    run_case(262147, 1001, Data::Random, 512, 128, false, true);
    run_case(1048576, 300, Data::Random, 128, 128, false, true);
    run_case(1048576, 97, Data::Zeros, 64, 128, false, false);
    run_case(1048576, 65, Data::Runs, 32, 256, false, true);
    if (!quick) {
        run_case(524288, 2048, Data::Recent, 512, 128, false, true);
        run_case(1048576, 512, Data::Recent, 256, 128, false, true);
    }
    std::printf("FAILURES: %d\n", failures);
    return failures ? 1 : 0;
}
