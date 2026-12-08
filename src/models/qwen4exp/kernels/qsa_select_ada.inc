// src/models/qwen4exp/kernels/qsa_select_ada.inc - Ada (sm_89) port, WS-SEL: the BF16 block scorer that also leaves
// the group maxima of qsa_block_topk_groups (qsa_topk_part.cu). Compiled only in an sm_89 build, included by
// qsa_select.cu inside its anonymous namespace, after block_scores_bf16_kernel.
//
// The scores are block_scores_bf16_kernel's, bit for bit (the rows below each query's n_bid; the tail block is not
// scored). Besides them, each query's largest score (as its order bits, order_key) of
//   g8[q][g]  : the 8-block group g (blocks 8g .. 8g + 7 below the query's n_bid),
//   g64[q][g] : the 64-block group g (one key stage of the CTA),
// written for every group that holds at least one of the query's complete blocks (rows of stride / 8 and stride / 64
// words). The tail block n_bid is not a complete block and is in no group.
//
// How the scores stay block_scores_bf16_kernel's: the same 32-query tiles and 64-block key stages over the same grid;
// every key element rounded to BF16 by the same cvt.rn.bf16x2 (when staged, or once a chunk by pooled_bf16_kernel:
// the same instruction on the same value), every query element the same way; the same products summed over the same
// 16 k a step into an FP32 accumulator that starts at zero, the eight steps in the same order; relu per head and the
// heads summed as (h0 + h1) + (h2 + h3).

// The MMA's operands are swapped against block_scores_bf16_kernel's: the keys are the A operand (16 blocks a tile, by
// ldmatrix from the staged keys) and the queries' indexer heads the B operand (8 columns: 2 queries x 4 heads, held
// in registers). Each product is a BF16 key element times a BF16 query element (exact in FP32), summed over the same
// 16 k a step into the same FP32 accumulator, step after step in the same order: the element block_scores_bf16_kernel
// computes. (That the tensor core sums a k step the same way whichever operand a value comes from is not documented;
// qsa_sel_ada_parity compares every score bit for bit.) A thread then holds two heads of one query (columns 2 lid,
// 2 lid + 1) for two blocks: relu(h0) + relu(h1) here and relu(h2) + relu(h3) on the lane beside it, added by one
// shuffle, (h0 + h1) + (h2 + h3) as the shuffles of block_scores_bf16_kernel add them (both lanes of a pair get the
// same sum: addition commutes). Warp w takes queries 4 w .. 4 w + 3 (n tiles 0 and 1) against the stage's 64 blocks
// (four m tiles); a lane stores and reduces the groups of query 2 (lid & 1) + (lid >> 1).
__device__ __forceinline__ void ada_ldmatrix_x4(uint32_t* a, const uint16_t* p) {
    const uint32_t addr = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(addr));
}

// BK: the keys come as BF16 rows of 128 (`pooled16`, pooled_bf16_kernel's), staged by cp.async; else FP32 rows
// (`pooled`, stride ps) rounded as they are staged, as block_scores_bf16_kernel does.
__device__ __forceinline__ void ada_cp16(void* dst, const void* src, bool full) {
    const uint32_t d = (uint32_t) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(full ? 16 : 0));
}

template <bool BK>
__global__ void __launch_bounds__(256, 2) block_scores_bf16_groups_kernel(const float* __restrict__ pooled, int64_t ps,
                                                                         const uint16_t* __restrict__ pooled16,
                                                                         const float* __restrict__ q_idx,
                                                                         const int32_t* __restrict__ steps, int64_t nq,
                                                                         int64_t max_blocks, int64_t reach,
                                                                         float* __restrict__ out,
                                                                         uint32_t* __restrict__ g8,
                                                                         uint32_t* __restrict__ g64) {
    extern __shared__ __align__(16) float bsm[];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.y * BF_QT;
    int* s_hi = reinterpret_cast<int*>(bsm + BF_SMEM / (int) sizeof(float));
    if (t == 0) *s_hi = 0;
    __syncthreads();
    if (t < BF_QT && q0 + t < nq) atomicMax(s_hi, steps[(q0 + t) * kStepCount + kStepNBid]);
    __syncthreads();
    const int64_t hi = *s_hi < reach ? *s_hi : reach;
    const int64_t first = (int64_t) blockIdx.x * BF_NB, stride = (int64_t) gridDim.x * BF_NB;
    if (first >= hi) return;
    const int64_t s8 = max_blocks / 8, s64s = max_blocks / 64;
    // B fragments: column gid of n tile nt is query q0 + 4 warp + 2 nt + gid / 4, indexer head gid % 4; k 2 lid (+ 1)
    // and 2 lid + 8 (+ 1) of each 16-wide step (block_scores_bf16_kernel's A fragment values, packed the same way)
    uint32_t qb[2][IDX_DIM / 16][2];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int64_t qr = q0 + warp * 4 + nt * 2 + gid / 4;
        const float* qp = q_idx + (qr < nq ? qr : 0) * IDX_HEADS * IDX_DIM + (gid % 4) * IDX_DIM;
#pragma unroll
        for (int k = 0; k < IDX_DIM / 16; ++k)
#pragma unroll
            for (int col = 0; col < 2; ++col) {
                float2 v = make_float2(0.f, 0.f);
                if (qr < nq) v = *reinterpret_cast<const float2*>(qp + k * 16 + lid * 2 + col * 8);
                qb[nt][k][col] = bf2(v.x, v.y);
            }
    }
    // this lane's query (the n tile lid & 1, its query lid >> 1)
    const int64_t qrow = q0 + warp * 4 + (lid & 1) * 2 + (lid >> 1);
    const int nbid = qrow < nq ? steps[qrow * kStepCount + kStepNBid] : 0;
    uint16_t* ksm = reinterpret_cast<uint16_t*>(bsm);
    constexpr int PF = BF_NB * IDX_DIM / 4 / 256;   // float4 a thread a stage
    float4 pf[PF];
    auto load = [&](int64_t b0) {
        if constexpr (!BK) {
#pragma unroll
            for (int i = 0; i < PF; ++i) {
                const int e = i * 256 + t, row = e / (IDX_DIM / 4), c = (e % (IDX_DIM / 4)) * 4;
                pf[i] = b0 + row < hi ? __ldg(reinterpret_cast<const float4*>(pooled + (b0 + row) * ps + c))
                                      : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
    };
    auto store = [&](int buf) {
        if constexpr (!BK) {
            uint16_t* dst = ksm + buf * BF_NB * BF_KS;
#pragma unroll
            for (int i = 0; i < PF; ++i) {
                const int e = i * 256 + t, row = e / (IDX_DIM / 4), c = (e % (IDX_DIM / 4)) * 4;
                *reinterpret_cast<uint2*>(dst + row * BF_KS + c) =
                    make_uint2(bf2(pf[i].x, pf[i].y), bf2(pf[i].z, pf[i].w));
            }
        }
    };
    // BK: a stage is 64 rows of 256 bytes, 16-byte copies (four a thread); rows at or past hi are zero-filled (the
    // zero keys of the FP32 staging)
    auto copy = [&](int64_t b0, int buf) {
        if constexpr (BK) {
            uint16_t* dst = ksm + buf * BF_NB * BF_KS;
#pragma unroll
            for (int i = 0; i < BF_NB * IDX_DIM / 8 / 256; ++i) {
                const int e = i * 256 + t, row = e / (IDX_DIM / 8), c = (e % (IDX_DIM / 8)) * 8;
                const bool in = b0 + row < hi;
                ada_cp16(dst + row * BF_KS + c, pooled16 + (in ? b0 + row : 0) * IDX_DIM + c, in);
            }
            asm volatile("cp.async.commit_group;\n" ::);
        }
    };
    auto settle = [&]() {
        if constexpr (BK) asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    };
    load(first);
    store(0);
    copy(first, 0);
    settle();
    __syncthreads();
    int buf = 0;
    for (int64_t b0 = first; b0 < hi; b0 += stride) {
        const bool more = b0 + stride < hi;
        if (more) load(b0 + stride);
        if (more) copy(b0 + stride, 1 - buf);
        const uint16_t* keys = ksm + buf * BF_NB * BF_KS;
        float acc[BF_NB / 16][2][4];
#pragma unroll
        for (int mt = 0; mt < BF_NB / 16; ++mt)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
#pragma unroll
        for (int k = 0; k < IDX_DIM / 16; ++k) {
#pragma unroll
            for (int mt = 0; mt < BF_NB / 16; ++mt) {
                uint32_t a[4];
                ada_ldmatrix_x4(a, keys + (mt * 16 + (lane & 15)) * BF_KS + k * 16 + (lane >> 4) * 8);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) mma_bf16(acc[mt][nt], a, qb[nt][k][0], qb[nt][k][1]);
            }
        }
        // acc[mt][nt][j]: block b0 + 16 mt + gid + 8 (j / 2), query 2 nt + lid / 2 of the warp, head 2 (lid & 1) + j % 2
        float gm[BF_NB / 8];   // this lane's query: the largest score of group 2 mt + h of the stage (-1: none)
#pragma unroll
        for (int mt = 0; mt < BF_NB / 16; ++mt) {
            float v[2][2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float p = fmaxf(acc[mt][nt][2 * h], 0.f) + fmaxf(acc[mt][nt][2 * h + 1], 0.f);
                    v[nt][h] = p + __shfl_xor_sync(0xffffffffu, p, 1);
                }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float s = (lid & 1) ? v[1][h] : v[0][h];
                const int64_t b = b0 + mt * 16 + gid + 8 * h;
                gm[2 * mt + h] = -1.f;
                if (qrow < nq && b < nbid && b < max_blocks) {
                    out[qrow * max_blocks + b] = s;
                    gm[2 * mt + h] = s;
                }
            }
        }
        // the groups' maxima over the eight lanes of the query (gid 0 .. 7, lane bits 2 .. 4), reduced and scattered:
        // lane gid ends with group gid (a score is >= 0, never NaN: the largest value has the largest key)
        float r4[4], r2[2];
        const bool u4 = (gid & 4) != 0, u2 = (gid & 2) != 0, u1 = (gid & 1) != 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float got = __shfl_xor_sync(0xffffffffu, u4 ? gm[i] : gm[4 + i], 16);
            r4[i] = fmaxf(u4 ? gm[4 + i] : gm[i], got);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float got = __shfl_xor_sync(0xffffffffu, u2 ? r4[i] : r4[2 + i], 8);
            r2[i] = fmaxf(u2 ? r4[2 + i] : r4[i], got);
        }
        float r1 = fmaxf(u1 ? r2[1] : r2[0], __shfl_xor_sync(0xffffffffu, u1 ? r2[0] : r2[1], 4));
        float m64 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 4));
        m64 = fmaxf(m64, __shfl_xor_sync(0xffffffffu, m64, 8));
        m64 = fmaxf(m64, __shfl_xor_sync(0xffffffffu, m64, 16));
        if (qrow < nq) {
            if (r1 >= 0.f) g8[qrow * s8 + (b0 >> 3) + gid] = order_key(r1);
            if (gid == 0 && m64 >= 0.f) g64[qrow * s64s + (b0 >> 6)] = order_key(m64);
        }
        if (more) store(1 - buf);
        settle();
        __syncthreads();
        buf = 1 - buf;
    }
}

// the pooled keys [0, n) as BF16 rows of 128 (the scorer's cvt.rn.bf16x2 on the same values, in the same order)
__global__ void __launch_bounds__(256) pooled_bf16_kernel(const float* __restrict__ pooled, int64_t ps, int64_t n,
                                                          uint16_t* __restrict__ out) {
    const int64_t e = (int64_t) blockIdx.x * 256 + threadIdx.x, row = e / (IDX_DIM / 4), c = (e % (IDX_DIM / 4)) * 4;
    if (row >= n) return;
    const float4 v = __ldg(reinterpret_cast<const float4*>(pooled + row * ps + c));
    *reinterpret_cast<uint2*>(out + row * IDX_DIM + c) = make_uint2(bf2(v.x, v.y), bf2(v.z, v.w));
}
constexpr int BF_GROUPS_SMEM = BF_SMEM + 16;
