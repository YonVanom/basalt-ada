#pragma once
// include/basalt/prefill/moe_fp4_ada.hpp - Ada (sm_89) NVFP4 experts on the f16 / bf16 tensor cores at full rate.
// The weights stay NVFP4 in place and are multiplied exactly (E2M1 code x UE4M3 scale has at most 6 significant
// bits). The activations are not rounded to FP4 or q8_1: they are plain f16 or bf16 rows (W4A16). A block's weight
// k-tile is dequantized once into shared memory, so the inner loop is ldmatrix + mma.sync only.
// Built in Ada builds only (src/prefill/moe_fp4_ada.cu); see docs/ada-port/STATUS-fp4.md.
#include <cstddef>
#include <cstdint>

namespace basalt::prefill::fp4a {

/// Experts a launch takes (their blob pointers travel in the kernel parameters).
constexpr int kMaxBatch = 128;

/// Whether the engine should take these kernels: the current device's f16 tensor cores run at the full rate (a
/// GeForce card as shipped runs FP32-accumulate f16 / bf16 MMA at half rate, where MMQ's int8 dot is as fast), measured
/// once per device against the int8 MMA; BASALT_ADA_FP4A=0 says no, =1 yes without measuring.
bool usable();

/// x[rows][ld floats] to 16-bit rows dst[rows][cols]: bf16 (round to nearest), or f16 (round to nearest, clamped to
/// the largest finite f16).
void rows_to_16(const float* x, int64_t rows, int64_t cols, int64_t ld, uint16_t* dst, bool bf16, void* stream);

/// blk_off[0..n]: the first 256-row block of each of n experts (n <= 1024; n + 1 row bounds on the device) and the total.
void plan_blocks(const int32_t* bounds, int n, int32_t* blk_off, void* stream);

/// Consecutive experts [e0, e0 + n) of a layer, rows grouped by expert. `bounds` (n + 1 absolute row bounds) and
/// `blk_off` (plan_blocks) are on the device. Gate/up reads token ids[row] of x, writes the
/// tail-scaled SwiGLU as bf16 rows h[row][ff]; down reads h and writes FP32 rows dm[row][n_embd].
struct Batch {
    int n = 0;
    const uint8_t* blob[kMaxBatch] = {};
    const int32_t* bounds = nullptr;
    const int32_t* blk_off = nullptr;
    const int32_t* ids = nullptr;
    const uint16_t* x = nullptr;    ///< [tokens][n_embd], f16 or bf16 (x_bf16)
    bool x_bf16 = false;
    int64_t total_rows = 0;         ///< an upper bound of the batch's rows (sizes the grid)
    size_t down_off = 0, tail_off = 0;
    uint16_t* h = nullptr;          ///< [rows][ff] bf16, absolute rows
    float* dm = nullptr;            ///< [rows][n_embd] FP32, absolute rows
    int n_embd = 0, ff = 0;         ///< multiples of 128 (n_embd) and 64 (ff)
};
void run_batch(const Batch& b, void* stream);

}  // namespace basalt::prefill::fp4a
