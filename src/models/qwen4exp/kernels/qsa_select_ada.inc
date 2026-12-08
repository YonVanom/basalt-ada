// src/models/qwen4exp/kernels/qsa_select_ada.inc - Ada (sm_89) port, WS-SEL: the BF16 block scorer that also leaves
// the group maxima of qsa_block_topk_groups (qsa_topk_part.cu). Compiled only in an sm_89 build, included by
// qsa_select.cu inside its anonymous namespace, after block_scores_bf16_kernel.
//
// The scores are block_scores_bf16_kernel's, bit for bit: the same A fragments, the same staged BF16 keys, the same
// MMAs in the same order, the same relu and the same two shuffles, the same rows and the same blocks written. Besides
// them, each query's largest score (as its order bits, order_key) of
//   g8[q][g]  : the 8-block group g (blocks 8g .. 8g + 7 below the query's n_bid),
//   g64[q][g] : the 64-block group g (one key stage of the CTA),
// written for every group that holds at least one of the query's complete blocks (rows of stride / 8 and stride / 64
// words). The tail block n_bid is not a complete block and is in no group.

__global__ void __launch_bounds__(256, 2) block_scores_bf16_groups_kernel(const float* __restrict__ pooled, int64_t ps,
                                                                       const float* __restrict__ q_idx,
                                                                       const int32_t* __restrict__ steps, int64_t nq,
                                                                       int64_t max_blocks, int64_t reach,
                                                                       float* __restrict__ out,
                                                                       uint32_t* __restrict__ g8,
                                                                       uint32_t* __restrict__ g64) {
    extern __shared__ __align__(16) float bsm[];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.y * BF_QT;
    // the key range: blocks below the tile's largest n_bid (each query writes below its own); the shared maximum
    // lives behind the key stages in the dynamic block (no static shared memory: see STATUS-attn.md)
    int* s_hi = reinterpret_cast<int*>(bsm + BF_SMEM / (int) sizeof(float));
    if (t == 0) *s_hi = 0;
    __syncthreads();
    if (t < BF_QT && q0 + t < nq) atomicMax(s_hi, steps[(q0 + t) * kStepCount + kStepNBid]);
    __syncthreads();
    const int64_t hi = *s_hi < reach ? *s_hi : reach;
    const int64_t first = (int64_t) blockIdx.x * BF_NB, stride = (int64_t) gridDim.x * BF_NB;
    if (first >= hi) return;
    const int64_t s8 = max_blocks / 8, s64s = max_blocks / 64;
    // A fragments: rows r = warp * 16 + gid (+ 8): query q0 + r / 4, indexer head r % 4
    uint32_t qa[IDX_DIM / 16][4];
    int nbid[2];
    int64_t qrow[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = warp * 16 + gid + half * 8;
        qrow[half] = q0 + r / 4;
        nbid[half] = qrow[half] < nq ? steps[qrow[half] * kStepCount + kStepNBid] : 0;
        const float* qp = q_idx + (qrow[half] < nq ? qrow[half] : 0) * IDX_HEADS * IDX_DIM + (r % 4) * IDX_DIM;
#pragma unroll
        for (int k = 0; k < IDX_DIM / 16; ++k)
#pragma unroll
            for (int col = 0; col < 2; ++col) {
                float2 v = make_float2(0.f, 0.f);
                if (qrow[half] < nq) v = *reinterpret_cast<const float2*>(qp + k * 16 + lid * 2 + col * 8);
                qa[k][half + 2 * col] = bf2(v.x, v.y);
            }
    }
    uint16_t* ksm = reinterpret_cast<uint16_t*>(bsm);
    constexpr int PF = BF_NB * IDX_DIM / 4 / 256;   // float4 a thread a stage
    float4 pf[PF];
    auto load = [&](int64_t b0) {
#pragma unroll
        for (int i = 0; i < PF; ++i) {
            const int e = i * 256 + t, row = e / (IDX_DIM / 4), c = (e % (IDX_DIM / 4)) * 4;
            pf[i] = b0 + row < hi ? __ldg(reinterpret_cast<const float4*>(pooled + (b0 + row) * ps + c))
                                  : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    auto store = [&](int buf) {
        uint16_t* dst = ksm + buf * BF_NB * BF_KS;
#pragma unroll
        for (int i = 0; i < PF; ++i) {
            const int e = i * 256 + t, row = e / (IDX_DIM / 4), c = (e % (IDX_DIM / 4)) * 4;
            *reinterpret_cast<uint2*>(dst + row * BF_KS + c) = make_uint2(bf2(pf[i].x, pf[i].y), bf2(pf[i].z, pf[i].w));
        }
    };
    load(first);
    store(0);
    __syncthreads();
    int buf = 0;
    for (int64_t b0 = first; b0 < hi; b0 += stride) {
        const bool more = b0 + stride < hi;
        if (more) load(b0 + stride);
        const uint16_t* keys = ksm + buf * BF_NB * BF_KS;
        float acc[BF_NB / 8][4];
#pragma unroll
        for (int n = 0; n < BF_NB / 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
        for (int k = 0; k < IDX_DIM / 16; ++k) {
#pragma unroll
            for (int n = 0; n < BF_NB / 8; ++n) {
                const uint16_t* kr = keys + (n * 8 + gid) * BF_KS + k * 16 + lid * 2;
                mma_bf16(acc[n], qa[k], *reinterpret_cast<const uint32_t*>(kr), *reinterpret_cast<const uint32_t*>(kr + 8));
            }
        }
        // acc[n][j]: row gid + 8 (j / 2) (head gid % 4), block b0 + 8 n + 2 lid + j % 2
        // gm[half][n]: this lane's largest score of group n (-1: none of the query's blocks)
        float gm[2][BF_NB / 8];
#pragma unroll
        for (int n = 0; n < BF_NB / 8; ++n) {
            gm[0][n] = gm[1][n] = -1.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v = fmaxf(acc[n][j], 0.f);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                const int half = j / 2;
                const int64_t b = b0 + n * 8 + lid * 2 + (j & 1);
                if ((gid & 3) == 0 && qrow[half] < nq && b < nbid[half] && b < max_blocks) {
                    out[qrow[half] * max_blocks + b] = v;
                    gm[half][n] = fmaxf(gm[half][n], v);
                }
            }
        }
        // the groups' maxima over their four lanes (the same gid), reduced and scattered: lane lid ends with groups
        // 2 lid and 2 lid + 1 (a score is >= 0, never NaN: the maximum of the values is the maximum of their keys)
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float r4[4], r2[2];
            const bool up2 = (lid & 2) != 0;   // keeps groups 4 .. 7
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float send = up2 ? gm[half][i] : gm[half][4 + i];
                const float got = __shfl_xor_sync(0xffffffffu, send, 2);
                r4[i] = fmaxf(up2 ? gm[half][4 + i] : gm[half][i], got);
            }
            const bool up1 = (lid & 1) != 0;   // keeps the upper two of the four
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float send = up1 ? r4[i] : r4[2 + i];
                const float got = __shfl_xor_sync(0xffffffffu, send, 1);
                r2[i] = fmaxf(up1 ? r4[2 + i] : r4[i], got);
            }
            // this lane: groups 4 (lid >> 1) + 2 (lid & 1) + {0, 1}, i.e. 2 lid + {0, 1}
            float s64 = fmaxf(r2[0], r2[1]);
            s64 = fmaxf(s64, __shfl_xor_sync(0xffffffffu, s64, 1));
            s64 = fmaxf(s64, __shfl_xor_sync(0xffffffffu, s64, 2));
            if ((gid & 3) == 0 && qrow[half] < nq) {
                uint32_t* d8 = g8 + qrow[half] * s8 + (b0 >> 3) + 2 * lid;
                if (r2[0] >= 0.f) d8[0] = order_key(r2[0]);
                if (r2[1] >= 0.f) d8[1] = order_key(r2[1]);
                if (lid == 0 && s64 >= 0.f) g64[qrow[half] * s64s + (b0 >> 6)] = order_key(s64);
            }
        }
        if (more) store(1 - buf);
        __syncthreads();
        buf = 1 - buf;
    }
}
constexpr int BF_GROUPS_SMEM = BF_SMEM + 16;

