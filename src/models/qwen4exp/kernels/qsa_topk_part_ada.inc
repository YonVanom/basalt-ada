// src/models/qwen4exp/kernels/qsa_topk_part_ada.inc - Ada (sm_89) port, WS-SEL: the prompt path's block top-k through
// group keys (qsa_block_topk_groups). Compiled only in an sm_89 build, included by qsa_topk_part.cu inside its
// anonymous namespace.
//
// The selection is qsa_block_topk_part's: the K largest of a query's complete-block keys (block_key: unique), the
// tail block's cells after them, every kept block's cells in ascending order (the K-th best gives its first
// last_cells). Only the way to those K keys differs. block_scores_bf16_groups_kernel left, per query, the largest score
// (order bits) of every 8-block group (g8) and of every 64-block group (g64). A group's key is that score's bits over
// the complement of the group index (unique, ties to the lower group, as blocks' ties go to the lower block). The K
// groups with the largest keys hold every one of the K best blocks: take a block x in another group gx; each of the K
// groups g above gx holds a block y_g of its largest score, which is >= gx's largest score >= x's score; if it is
// equal, g lies below gx, so y_g lies below x. Either way y_g's block key beats x's, and these are K distinct blocks.
// The same argument one level up: the K best 8-block groups lie in the K best 64-block groups. So:
//   level 2: the K best of a query's 64-block group keys (up to GCAP of them),
//   level 1: the K best of the 8-block groups in those (up to 8 K keys),
//   level 0: the K best of the blocks in those (up to 8 K keys),
// each an exact select over at most GCAP unique keys (select_topk / the fast histogram of qsa_topk_part.cu: the K
// largest of a set, in any order). A query starts at the lowest level whose whole set fits GCAP. The kept blocks are
// sorted by index and their cells written as emit_cells writes them.

constexpr int GITEMS = 17;                // keys a thread a level
constexpr int GCAP = GITEMS * PT;         // 4,352 >= 8 * KMAX
constexpr int GSORT = 1024;               // the emit's sort (>= KMAX)
static_assert(8 * KMAX <= GCAP && KMAX <= GSORT, "a level holds the groups of K kept ones");
static_assert(kQsaGroupsMaxBlocks == (int64_t) GCAP * 64, "qsa_select.hpp states the reach");

// select_topk_fast without its 16-item limit (the 32-bit item masks hold up to 32 items; a level's tie list is the
// fast path's boundary bin, at most 128 keys): the same function
template <int Items, class Store>
__device__ void select_topk_fast_ada(uint64_t (&keys)[Items], int count, int K, Storage& s, Store store) {
    static_assert(Items <= 32);
    if (count <= K) {
        select_topk(keys, count, K, s, store);
        return;
    }
    const int tid = threadIdx.x, lane = tid % 32;
    unsigned highest = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) highest = max(highest, (unsigned) (keys[j] >> 32));
    highest = __reduce_max_sync(~0u, highest);
    if (lane == 0) s.temp.differences[tid / 32] = highest;
    __syncthreads();
    if (tid < 32) {
        highest = __reduce_max_sync(~0u, tid < 8 ? s.temp.differences[tid] : 0u);
        if (tid == 0) s.anchor = highest > (4u << 23) ? highest - (4u << 23) : 0u;
    }
    __syncthreads();
    const unsigned base = (unsigned) s.anchor;
    const auto bin_for = [&](uint64_t key) {
        const unsigned score = (unsigned) (key >> 32);
        return min(255u, (max(base, score) - base) >> 17);
    };
    for (int i = tid; i < 4 * 256; i += PT) s.temp.histogram[i / 256][i % 256] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j]) atomicAdd(&s.temp.histogram[(tid / 32) % 4][bin_for(keys[j])], 1);
    __syncthreads();
    int n = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) n += s.temp.histogram[i][tid];
    __syncthreads();
    int below;
    Scan(s.temp.scan).ExclusiveSum(n, below);
    const int above = count - below - n;
    __syncthreads();
    if (above < K && above + n >= K) {
        s.shift = tid;
        s.remaining = K - above;
        s.selected_count = n;
    }
    __syncthreads();
    const unsigned cutoff = (unsigned) s.shift;
    const int boundary = s.selected_count, keep = s.remaining;
    __syncthreads();
    if (boundary > 128 && keep != boundary) {
        select_topk(keys, count, K, s, store);
        return;
    }
    unsigned in = 0, equal = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const unsigned bin = bin_for(keys[j]);
        if (keys[j] && (bin > cutoff || (keep == boundary && bin == cutoff))) in |= 1u << j;
        if (keys[j] && bin == cutoff && keep != boundary) equal |= 1u << j;
    }
    int rank;
    // at most GCAP keys: the two counts scan together in the halves of one integer
    Scan(s.temp.scan).ExclusiveSum((__popc(in) << 16) + __popc(equal), rank);
    __syncthreads();
    uint64_t* ties = s.temp.ties;
    int i = rank >> 16, t = rank & 65535;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (in & (1u << j)) store(i++, keys[j]);
        if (equal & (1u << j)) ties[t++] = keys[j];
    }
    if (keep == boundary) return;
    __syncthreads();
    if (tid < boundary) {
        const uint64_t key = ties[tid];
        int better = 0;
        for (int p = 0; p < boundary; ++p) better += ties[p] > key;
        if (better < keep) store(K - keep + better, key);
    }
}

// a group's key: its largest score's order bits over the complement of the group index (unique)
__device__ __forceinline__ uint64_t group_key(uint32_t bits, int g) {
    return ((uint64_t) bits << 32) | (uint32_t) (0xffffffffu - (uint32_t) g);
}

// one CTA per query
__global__ void __launch_bounds__(PT) group_select_kernel(const float* __restrict__ scores,
                                                          const uint32_t* __restrict__ g8,
                                                          const uint32_t* __restrict__ g64,
                                                          const int32_t* __restrict__ steps, int64_t stride,
                                                          int64_t cap, int32_t* __restrict__ ids) {
    __shared__ Selection m;
    __shared__ uint32_t order[GSORT];
    const int64_t qi = blockIdx.x;
    const Query q = query_of(steps, qi);
    int32_t* out = ids + qi * cap;
    const int tid = threadIdx.x;
    if (q.n_kv <= q.width) {   // every cell: the identity
        for (int j = tid; j < q.n_kv; j += PT) out[j] = j;
        return;
    }
    const int nb = q.n_bid, ng8 = (nb + 7) / 8, ng64 = (nb + 63) / 64;
    const float* sc = scores + qi * stride;
    const uint32_t* k8 = g8 + qi * (stride / 8);
    const uint32_t* k64 = g64 + qi * (stride / 64);
    uint64_t keys[GITEMS];
    int level, count;
    if (nb <= GCAP) {
        level = 0;
        count = nb;
#pragma unroll
        for (int j = 0; j < GITEMS; ++j) {
            const int i = j * PT + tid;
            keys[j] = i < nb ? block_key(__ldg(sc + i), i) : 0ull;
        }
    } else if (ng8 <= GCAP) {
        level = 1;
        count = ng8;
#pragma unroll
        for (int j = 0; j < GITEMS; ++j) {
            const int i = j * PT + tid;
            keys[j] = i < ng8 ? group_key(__ldg(k8 + i), i) : 0ull;
        }
    } else {   // ng64 <= GCAP (the host's check)
        level = 2;
        count = ng64;
#pragma unroll
        for (int j = 0; j < GITEMS; ++j) {
            const int i = j * PT + tid;
            keys[j] = i < ng64 ? group_key(__ldg(k64 + i), i) : 0ull;
        }
    }
    for (;;) {
        select_topk_fast_ada(keys, count, q.K, m.s, [&](int r, uint64_t k) { m.sel[r] = k; });
        __syncthreads();
        if (level == 0) break;
        // the next level: the 8 parts (8-block groups or blocks) of each kept group
        const int kept = min(count, q.K);
        int valid = 0;
#pragma unroll
        for (int j = 0; j < GITEMS; ++j) {
            const int i = j * PT + tid;
            uint64_t key = 0ull;
            if (i < kept * 8) {
                if (level == 2) {
                    const int g = key_id(m.sel[i >> 3]) * 8 + (i & 7);
                    if (g < ng8) key = group_key(__ldg(k8 + g), g);
                } else {
                    const int b = key_id(m.sel[i >> 3]) * 8 + (i & 7);
                    if (b < nb) key = block_key(__ldg(sc + b), b);
                }
            }
            keys[j] = key;
            valid += key != 0ull;
        }
        int ignore;
        Scan(m.s.temp.scan).ExclusiveSum(valid, ignore, count);
        __syncthreads();
        --level;
    }
    // the K kept blocks by index; the smallest key gives its first last_cells cells
    if (tid == 0) m.low = ~0ull;
    __syncthreads();
    for (int i = tid; i < GSORT; i += PT) {
        if (i < q.K) {
            order[i] = (uint32_t) key_id(m.sel[i]);
            atomicMin(&m.low, (unsigned long long) m.sel[i]);
        } else {
            order[i] = 0xffffffffu;
        }
    }
    __syncthreads();
    for (int k = 2; k <= GSORT; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int p = tid; p < GSORT / 2; p += PT) {
                const int i = 2 * p - (p & (j - 1)), o = i + j;
                const uint32_t a = order[i], b = order[o];
                if ((a > b) == ((i & k) == 0)) {
                    order[i] = b;
                    order[o] = a;
                }
            }
            __syncthreads();
        }
    const int last = key_id((uint64_t) m.low);
    for (int r = tid; r < q.K; r += PT) {
        const int b = (int) order[r];
        int at = r * RB;
        if (b > last) at -= RB - q.last_cells;
        const int nc = b == last ? q.last_cells : RB;
        for (int k = 0; k < nc; ++k) out[at + k] = b * RB + k;
    }
    const int head = q.width - q.tail_cells;
    for (int k = tid; k < q.tail_cells; k += PT) out[head + k] = q.n_bid * RB + k;
}
