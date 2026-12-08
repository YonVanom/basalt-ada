// SPDX-License-Identifier: MIT
// src/prefill/mmq/mmq_ada.cuh - Ada port (WS-MOE): mul_mat_q_ada, the sm_89 form of mmq.cuh's mul_mat_q for NVFP4
// weights, included by mmq.cuh in the sm_89 build only (BASALT_CUDA_CC == 89).  Derived from mmq.cuh (llama.cpp
// commit 3cf03257f219afbe7334045ff7c6a06ac68c627d, ggml/src/ggml-cuda/mmq.cuh, MIT, copyright (c) 2023-2026 The ggml
// authors; see THIRD_PARTY_LICENSES) and Basalt's NVFP4 tile loader.
//
// The same bits as mul_mat_q<GGML_TYPE_NVFP4, J, false>, by construction: the same tile configs and tile widths, the
// same stream-k split of the work between blocks and the same fixup kernel (mul_mat_q_stream_k_fixup), the same tile
// in shared memory (ggml_cuda_mmq_load_tiles_nvfp4's layout and values), the same dot
// (ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma, called on the same tiles in the same order) and the same write-back.
// What differs is how the tiles get to shared memory, and where the activation rows come from:
//
//   - mul_mat_q loads each 256-value K step with plain loads between two __syncthreads, nothing in flight during the
//     MMAs (one block of 8 warps an SM: 254 registers).  Here the next 128 activation values and the next 256
//     weight values are in flight (cp.async into a second activation buffer and a raw weight buffer) while the
//     current ones are multiplied; the raw NVFP4 blocks are then converted to the tile in shared memory.  99.3 KB of
//     shared memory at J = 128 (mul_mat_q: 62 KB; sm_89 allows 99 KB a block).
//   - optionally (`y_rows`) activation row r of the product is row y_rows[r] of `y`: the prompt's routed rows read
//     their token's q8_1 row in place, so the activations are quantized once a token instead of once a routed row
//     (top-8: 8 times) and never written out in routed order.  The bytes read are the bytes mul_mat_q reads from the
//     routed copy, so the products are the same bits.
#pragma once

namespace mmq_ada {

static constexpr int kRows  = 128;                                       // weight rows a tile (I)
static constexpr int kYInts = sizeof(block_q8_1_mmq) / sizeof(int);      // 36: 128 values of one activation row
static constexpr int kXRaw  = 4 * sizeof(block_nvfp4);                   // 144: 256 values of one weight row

template <int J> static constexpr __host__ __device__ int nthreads() { return ggml_cuda_mmq_get_nthreads(GGML_TYPE_NVFP4, J, false); }
template <int J> static constexpr __host__ __device__ int sram_stride() { return ggml_cuda_mmq_get_sram_stride(GGML_TYPE_NVFP4, J, false); }

// shared memory: two activation steps, the weight tile, the raw weight step, the tile's dst rows and activation rows
template <int J> static constexpr __host__ __device__ int nbytes_shared() {
    return 2 * J * kYInts * 4 + kRows * sram_stride<J>() * 4 + kRows * kXRaw + 2 * J * 4;
}

static __device__ __forceinline__ void cp_async16(void * smem, const void * gmem) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s), "l"(gmem) : "memory");
}
static __device__ __forceinline__ void cp_async4(void * smem, const void * gmem) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(s), "l"(gmem) : "memory");
}
static __device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int n> static __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(n) : "memory"); }

// 256 values (4 NVFP4 blocks from block kb) of the tile's 128 weight rows into `raw`, 144 bytes a row; 16-byte copies
// where the rows allow them
template <int NT>
static __device__ __forceinline__ void load_x_raw(uint8_t * __restrict__ raw, const block_nvfp4 * __restrict__ x, const int stride_row_x,
                                                  const int kb, const bool a16, const int tid) {
    if (a16) {
#pragma unroll
        for (int i0 = 0; i0 < kRows * kXRaw / 16; i0 += NT) {
            const int i = i0 + tid;
            if (i < kRows * kXRaw / 16) {
                const int row = i / (kXRaw / 16), c = i % (kXRaw / 16);
                cp_async16(raw + row * kXRaw + 16 * c, (const uint8_t *) (x + row * stride_row_x + kb) + 16 * c);
            }
        }
    } else {
        for (int i = tid; i < kRows * kXRaw / 4; i += NT) {
            const int row = i / (kXRaw / 4), c = i % (kXRaw / 4);
            cp_async4(raw + row * kXRaw + 4 * c, (const uint8_t *) (x + row * stride_row_x + kb) + 4 * c);
        }
    }
}

// ggml_cuda_mmq_load_tiles_nvfp4, reading the raw step in shared memory instead of global memory: the same tile
template <int J>
static __device__ __forceinline__ void convert_x(const uint8_t * __restrict__ raw, int * __restrict__ x_tile) {
    constexpr int warp_size = 32;
    constexpr int nwarps    = nthreads<J>() / warp_size;
    constexpr int stride    = sram_stride<J>();
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
    constexpr int nsub            = QK_NVFP4 / QK_NVFP4_SUB;
    constexpr int threads_per_row = MMQ_ITER_K / QK_NVFP4_SUB;
    constexpr int nrows           = warp_size / threads_per_row;
    const int txi = threadIdx.x % threads_per_row;
    const int kbx = txi / nsub;
    const int sb  = txi % nsub;
#pragma unroll
    for (int i0 = 0; i0 < kRows; i0 += nrows*nwarps) {
        const int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;
        const block_nvfp4 * bxi = (const block_nvfp4 *) (raw + i * kXRaw) + kbx;
        const int2 v0 = get_int_from_table_16(get_int_b4(bxi->qs, 2*sb + 0), kvalues_fp4);
        const int2 v1 = get_int_from_table_16(get_int_b4(bxi->qs, 2*sb + 1), kvalues_fp4);
        const int k0 = 4*txi;
        *(int4 *) (x_qs + i*stride + k0) = make_int4(v0.x, v1.x, v0.y, v1.y);
        x_df[i*stride + txi] = ggml_cuda_mmq_nvfp4_scale(bxi->d[sb]);
    }
}

// one 128-value activation step of the tile's J rows: tile row j is row src[j] of the step's block column
template <int J, int NT>
static __device__ __forceinline__ void load_y(int * __restrict__ ys, const int * __restrict__ y_step, const int * __restrict__ src, const int tid) {
    constexpr int n16 = J * kYInts / 4;   // 9 copies a row
#pragma unroll
    for (int i0 = 0; i0 < n16; i0 += NT) {
        const int i = i0 + tid;
        if (n16 % NT == 0 || i < n16) {
            const int j = i / (kYInts / 4), c = i % (kYInts / 4);
            cp_async16(ys + 4 * i, y_step + src[j] * kYInts + 4 * c);
        }
    }
}

// mul_mat_q_process_tile: the K range [kb0_start, kb0_stop) of one tile, 256 values an iteration, the same two dot
// calls an iteration on the same tiles.  `src` (shared memory): the tile's J activation rows.
template <int J>
static __device__ __forceinline__ void process_tile(
        const block_nvfp4 * __restrict__ xb, const int stride_row_x, const bool a16, const int * __restrict__ y, const int ncols_y,
        const int * __restrict__ src, const int * __restrict__ ids_dst, float * __restrict__ dst, const int offset_dst,
        float * __restrict__ tmp_fixup, const int stride_col_dst, const int tile_y_max_j, const int kb0_start,
        const int kb0_stop, const bool fixup) {
    constexpr ggml_type type = GGML_TYPE_NVFP4;
    constexpr int NT = nthreads<J>();
    constexpr int I  = kRows;
    constexpr int blocks_per_iter = MMQ_ITER_K / QK_NVFP4;   // 4
    constexpr ggml_cuda_mmq_write_back_t write_back = ggml_cuda_mmq_get_write_back<type, J, false>();

    extern __shared__ int data_mul_mat_q_ada[];
    int * ys0 = data_mul_mat_q_ada;
    int * ys1 = ys0 + J * kYInts;
    int * xs  = ys1 + J * kYInts;
    uint8_t * xraw = (uint8_t *) (xs + kRows * sram_stride<J>());

    const int tid = threadIdx.y * 32 + threadIdx.x;
    float sum[J*I / NT] = {0.0f};

    // activation step s (values 128 s .. 128 s + 127): block column s of y
    const int64_t col_ints = (int64_t) ncols_y * kYInts;

    load_x_raw<NT>(xraw, xb, stride_row_x, kb0_start, a16, tid);
    load_y<J, NT>(ys0, y + (kb0_start / 2) * col_ints, src, tid);
    cp_async_commit();

    for (int kb0 = kb0_start; kb0 < kb0_stop; kb0 += blocks_per_iter) {
        const bool more = kb0 + blocks_per_iter < kb0_stop;
        cp_async_wait<0>();
        __syncthreads();                       // this step's weights and first activations landed; the last step is done with xs, ys1
        convert_x<J>(xraw, xs);
        __syncthreads();                       // the weight tile is ready, xraw is free
        load_y<J, NT>(ys1, y + (kb0 / 2 + 1) * col_ints, src, tid);
        cp_async_commit();
        if (more) load_x_raw<NT>(xraw, xb, stride_row_x, kb0 + blocks_per_iter, a16, tid);
        cp_async_commit();
        ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma<type, J, false>(xs, ys0, sum, 0);
        cp_async_wait<1>();
        __syncthreads();                       // the second activations landed; everyone is done with ys0
        if (more) load_y<J, NT>(ys0, y + (kb0 / 2 + 2) * col_ints, src, tid);
        cp_async_commit();
        ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma<type, J, false>(xs, ys1, sum, MMQ_TILE_NE_K);
    }
    cp_async_wait<0>();

    write_back(sum, ids_dst, fixup ? tmp_fixup + blockIdx.x*(J*I) : dst + offset_dst, fixup ? I : stride_col_dst,
               I - 1, fixup ? J : tile_y_max_j);
}

}  // namespace mmq_ada

// mul_mat_q<GGML_TYPE_NVFP4, J, false> (its stream-k branch, the one these configs take, for the MoE form: ids_dst and
// expert_bounds given, one sample, a channel per expert), line for line, with mmq_ada::process_tile.  `y_rows`
// (optional): activation row r is row y_rows[r] of y, whose block columns hold ncols_y rows; without it row r is row r.
template <int J>
__launch_bounds__(mmq_ada::nthreads<J>(), 1)
static __global__ void mul_mat_q_ada(
        const char * __restrict__ x, const char * const * __restrict__ x_ptrs, const int * __restrict__ y, const int32_t * __restrict__ y_rows,
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds, float * __restrict__ dst, float * __restrict__ tmp_fixup,
        const uint3 blocks_per_ne00, const int nrows_x, const int stride_row_x, const int ncols_y, const int stride_col_dst,
        const uint3 nchannels_y, const int stride_channel_x, const uint3 ntx) {
    constexpr ggml_type type = GGML_TYPE_NVFP4;
    constexpr int warp_size = 32;
    constexpr int nwarps    = mmq_ada::nthreads<J>() / warp_size;
    constexpr int qk        = ggml_cuda_type_traits<type>::qk;
    constexpr int I         = mmq_ada::kRows;
    static_assert(ggml_cuda_mmq_get_I(type, J, false) == I && ggml_cuda_mmq_get_stream_k(type, J, false), "mul_mat_q's NVFP4 tiles");

    const uint32_t nty = (nrows_x + I - 1) / I;

    extern __shared__ int data_mul_mat_q_ada[];
    int * ids_dst_shared = data_mul_mat_q_ada + (mmq_ada::nbytes_shared<J>() / 4 - 2 * J);
    int * src_shared     = ids_dst_shared + J;

    constexpr int ITER_K          = ggml_cuda_mmq_get_K_vram(type, J, false);
    constexpr int blocks_per_iter = ITER_K / qk;

    int kbc      = int64_t(blockIdx.x)    *(nchannels_y.z*ntx.z*nty*blocks_per_ne00.z) / gridDim.x;
    int kbc_stop = int64_t(blockIdx.x + 1)*(nchannels_y.z*ntx.z*nty*blocks_per_ne00.z) / gridDim.x;

    kbc      -= fastmodulo(kbc,      blocks_per_ne00) % blocks_per_iter;
    kbc_stop -= fastmodulo(kbc_stop, blocks_per_ne00) % blocks_per_iter;

    int kb0_start = fastmodulo(kbc, blocks_per_ne00);
    int kb0_stop  = min(blocks_per_ne00.z, uint32_t(kb0_start + kbc_stop - kbc));
    for (;;) {
        const bool fixup = !(kbc < kbc_stop && kb0_stop == int(blocks_per_ne00.z));
        if (fixup && kbc >= kbc_stop) {
            return;
        }

        int tmp = fastdiv(kbc, blocks_per_ne00);
        uint2 tmp2 = fast_div_modulo(tmp, ntx);
        const int jt = tmp2.y;
        tmp = tmp2.x;
        tmp2 = fast_div_modulo(tmp, nchannels_y);
        const int zt = tmp2.y;
        const int it = tmp2.x;

        const int col_low  = expert_bounds[zt + 0];
        const int col_diff = expert_bounds[zt + 1] - col_low;

        if (jt*J >= col_diff) {
            if (fixup) {
                return;
            }

            kbc += blocks_per_ne00.z;
            kbc -= fastmodulo(kbc, blocks_per_ne00);

            kb0_start = 0;
            kb0_stop  = min(blocks_per_ne00.z, uint32_t(kbc_stop - kbc));

            continue;
        }

        __syncthreads();
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps*warp_size) {
            const int j = j0 + threadIdx.y*warp_size + threadIdx.x;

            if (j0 + nwarps*warp_size > J && j >= J) {
                break;
            }

            if (fixup) {
                ids_dst_shared[j] = j; // The memory layout for the fixup buffer is always contiguous, therefore reset ids.
            } else if (jt*J + j < col_diff) {
                ids_dst_shared[j] = ids_dst[col_low + jt*J + j];
            }
            // the activation row of tile column j.  A column past the expert's rows is computed and never written:
            // it reads the row mul_mat_q reads there, or with y_rows the expert's first row.
            const int r = col_low + jt*J + j;
            src_shared[j] = y_rows == nullptr ? r : y_rows[jt*J + j < col_diff ? r : col_low];
        }
        __syncthreads();

        const int offset_dst   = it*I;
        const int tile_y_max_j = col_diff - jt*J - 1;

        const block_nvfp4 * xb = (const block_nvfp4 *) mmq_x_of(x, x_ptrs, zt) + it*I*stride_row_x + zt*stride_channel_x;
        const bool a16 = (uintptr_t) xb % 16 == 0 && (stride_row_x * sizeof(block_nvfp4)) % 16 == 0;

        mmq_ada::process_tile<J>(xb, stride_row_x, a16, y, ncols_y, src_shared, ids_dst_shared, dst, offset_dst, tmp_fixup,
                                 stride_col_dst, tile_y_max_j, kb0_start, kb0_stop, fixup);

        if (fixup) {
            return;
        }

        kbc += blocks_per_ne00.z;
        kbc -= fastmodulo(kbc, blocks_per_ne00);

        kb0_start = 0;
        kb0_stop  = min(blocks_per_ne00.z, uint32_t(kbc_stop - kbc));
    }
}
