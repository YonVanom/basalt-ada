// src/prefill/moe_fp4_ada.cu - see include/basalt/prefill/moe_fp4_ada.hpp.
// One block: up to 256 rows (tokens) of an expert x 128 weight rows, sixteen warps (warp = 64 tokens x 32 weight rows).
// Per 64-value k-tile: the activations (16-bit rows) and the weight rows' NVFP4 bytes arrive by cp.async, every thread
// dequantizes one 16-value sub-block of the weight tile to f16 / bf16 in shared memory, then each warp runs
// 6 ldmatrix + 16 mma.sync per 16 values. A row's FP32 sum runs over k in a fixed order that does not depend on the
// tile, the block or the batch.
#include "basalt/prefill/moe_fp4_ada.hpp"

#include "basalt/core/cuda_cc.hpp"
#include "basalt/log.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>

#if BASALT_ADA
#include "../kernels/cuda/fp4_cvt.cuh"

namespace basalt::prefill::fp4a {
namespace {

constexpr int kTiles = 4;        // 64-token tiles a block
constexpr int kThreads = kTiles * 128;   // a warp: one tile's 64 tokens x 32 weight rows
constexpr int kRows = 128;       // weight rows a block
constexpr int kTok = kTiles * 64;        // tokens (rows) a block
constexpr int kKT = 64;          // values a pipeline stage
constexpr int kNS = 2;           // stages
constexpr int kARow = kKT * 2;   // bytes of a staged activation row: 8 chunks of 16
constexpr int kAStage = kTok * kARow;      // 16384
constexpr int kBCode = 36;                 // a weight row's NVFP4 block: 4 scale bytes, 32 code bytes
constexpr int kBCodeStage = kRows * kBCode;   // 4608
constexpr int kB16 = kRows * kARow;        // 16384: the dequantized weight tile
constexpr int kSmem = kNS * (kAStage + kBCodeStage) + kB16 + kTok * 4;   // 92160

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill fp4a: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

template <bool BF> __device__ __forceinline__ void mma16(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    if constexpr (BF)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    else
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// the bf16 bytes of the E2M1 magnitudes 0..7 (0, 0.5, 1, 1.5, 2, 3, 4, 6): 0000 3F00 3F80 3FC0 4000 4040 4080 40C0
constexpr uint32_t kBfHiLo = 0x3F3F3F00u, kBfHiHi = 0x40404040u, kBfLoLo = 0xC0800000u, kBfLoHi = 0xC0804000u;
// e2m1x8_f16x2's layout (d[j]: byte j's two codes, the low nibble in the lower half) with bf16 values
__device__ __forceinline__ void e2m1x8_bf16x2(uint32_t w, uint32_t (&d)[4]) {
    const uint32_t ml = w & 0x07070707u, mh = (w >> 4) & 0x07070707u;
    const uint32_t ul = ml | (ml >> 4), uh = mh | (mh >> 4);
    const uint32_t sl = (ul & 0xFFu) | ((ul >> 8) & 0xFF00u), sh = (uh & 0xFFu) | ((uh >> 8) & 0xFF00u);
    const uint32_t hl = __byte_perm(kBfHiLo, kBfHiHi, sl) | ((w & 0x08080808u) << 4);
    const uint32_t hh = __byte_perm(kBfHiLo, kBfHiHi, sh) | (w & 0x80808080u);
    const uint32_t ll = __byte_perm(kBfLoLo, kBfLoHi, sl), lh = __byte_perm(kBfLoLo, kBfLoHi, sh);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t sel = (uint32_t) j | ((uint32_t) (4 + j) << 4);   // byte j of the low bytes, byte j of the high ones
        d[j] = (__byte_perm(ll, hl, sel) & 0xFFFFu) | (__byte_perm(lh, hh, sel) << 16);
    }
}
__device__ __forceinline__ uint32_t mul16x2(uint32_t a, uint32_t b, bool bf) {
    uint32_t d;
    if (bf) {
        asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
    } else {
        const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
        d = *reinterpret_cast<const uint32_t*>(&v);
    }
    return d;
}

// mmq::swiglu's tail-scaled SwiGLU (moe_fp4.cu's swiglu_tail)
__device__ __forceinline__ float swiglu_tail(float g, float u, float4 s) {
    float g1, u1, t, e, d, rc, q, p, h;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(g1) : "f"(g), "f"(s.x));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(u1) : "f"(u), "f"(s.y));
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g1));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rc) : "f"(d));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(q) : "f"(g1), "f"(rc));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(p) : "f"(u1), "f"(q));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(h) : "f"(s.z), "f"(p));
    return h;
}

struct Args {
    const uint8_t* blob[kMaxBatch];
    size_t w_off, tail_off;
    int w_cols, half, n;
    const uint16_t* a16;       // GATHER: [tokens][w_cols]; else [rows][w_cols], absolute rows
    const int32_t* bounds;
    const int32_t* blk_off;
    const int32_t* ids;
    uint16_t* dst16;
    float* dst;
    int64_t ld_dst;
};

// the weight row behind tile row sr of block rb (SWIGLU: 64 gate rows, then the 64 up rows of the same outputs)
template <bool SWIGLU> __device__ __forceinline__ int64_t b_row(int rb, int sr, int half) {
    if (!SWIGLU) return (int64_t) rb * kRows + sr;
    return sr < 64 ? (int64_t) rb * 64 + sr : (int64_t) half + rb * 64 + (sr - 64);
}
// the first tile row of a warp's n-tile r (SWIGLU: tiles 0-1 gate rows, 2-3 the up rows of the same outputs)
template <bool SWIGLU> __device__ __forceinline__ int b_tile_row(int warp_n, int r) {
    if (!SWIGLU) return warp_n * 32 + r * 8;
    return r < 2 ? warp_n * 16 + r * 8 : 64 + warp_n * 16 + (r - 2) * 8;
}
// a staged 16-bit row's chunk c (16 bytes) of row r: rotated with the row, so eight rows of an ldmatrix hit 32 banks
__device__ __forceinline__ int chunk_at(int r, int c) { return (c ^ (r & 7)) << 4; }

// GATHER: activation row = token ids[row]; SWIGLU: the gate/up product, bf16 SwiGLU out; BF: bf16 operands (else f16)
template <bool GATHER, bool SWIGLU, bool BF>
__global__ __launch_bounds__(kThreads, 1) void gemm_kernel(const Args a) {
    const int b_end = a.blk_off[a.n];
    const int y = a.blk_off[0] + (int) blockIdx.y;
    if (y >= b_end) return;
    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t* const sa = smem;
    uint8_t* const sbc = smem + kNS * kAStage;
    uint8_t* const sb16 = sbc + kNS * kBCodeStage;
    int32_t* const tok_s = (int32_t*) (sb16 + kB16);

    int lo = 0, hi = a.n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
    }
    const int j = lo, tp = y - a.blk_off[lo];
    const int rb = (int) blockIdx.x;
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * kTok;
    if (first >= cnt) return;
    const int nrows = min(kTok, cnt - first);
    const int ntiles = (nrows + 63) / 64;
    const int nkt = a.w_cols / kKT;
    const size_t row_bytes = (size_t) nkt * kBCode;
    const uint8_t* const blob = a.blob[j];
    const int64_t brow0 = a.bounds[j] + first;
    const int tid = (int) threadIdx.x;

    // a padded row reads the block's first row: its outputs are never stored
    if (tid < kTok) {
        const int64_t row = brow0 + (tid < nrows ? tid : 0);
        tok_s[tid] = GATHER ? a.ids[row] : (int32_t) (row - brow0);
    }
    __syncthreads();
    // this thread's activation chunks of a stage: chunk tid & 7 of row (tid >> 3) of each tile
    const int a_chunk = tid & 7;
    const uint8_t* a_src[kTiles];
    int a_dst[kTiles];
#pragma unroll
    for (int i = 0; i < kTiles; ++i) {
        const int r = (tid >> 3) + 64 * i;
        const int64_t srow = GATHER ? (int64_t) tok_s[r] : brow0 + tok_s[r];
        a_src[i] = (const uint8_t*) a.a16 + (size_t) srow * (size_t) (a.w_cols * 2) + 16 * a_chunk;
        a_dst[i] = r * kARow + chunk_at(r, a_chunk);
    }
    // its part of weight row tid >> 2: sub-block tid & 3 to dequantize; of the block's nine words, 0..2, 3..4, 5..6 or 7..8
    const int w_row = tid >> 2, w_part = tid & 3;
    const int w_w0 = w_part ? 2 * w_part + 1 : 0;
    const uint8_t* const w_src = blob + a.w_off + (size_t) b_row<SWIGLU>(rb, w_row, a.half) * row_bytes + 4 * w_w0;
    const int w_dst = w_row * kBCode + 4 * w_w0;

    auto load_stage = [&](int stage, int kt) {
        uint8_t* as = sa + stage * kAStage;
#pragma unroll
        for (int i = 0; i < kTiles; ++i)
            if (i < ntiles) cp_async16(as + a_dst[i], a_src[i] + (size_t) kt * kARow);
        uint8_t* bd = sbc + stage * kBCodeStage + w_dst;
        const uint8_t* bsrc = w_src + (size_t) kt * kBCode;
        cp_async4(bd, bsrc);
        cp_async4(bd + 4, bsrc + 4);
        if (!w_part) cp_async4(bd + 8, bsrc + 8);
    };

    const int lane = tid & 31, warp = tid >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    const int l8 = lane & 7, lq = lane >> 3;

    float acc[4][4][4] = {};
#pragma unroll
    for (int s = 0; s < kNS - 1; ++s) {
        if (s < nkt) load_stage(s, s);
        cp_commit();
    }
    for (int kt = 0; kt < nkt; ++kt) {
        cp_wait<kNS - 2>();
        __syncthreads();
        if (kt + kNS - 1 < nkt) load_stage((kt + kNS - 1) % kNS, kt + kNS - 1);
        cp_commit();
        const int stage = kt % kNS;
        {   // this thread's sub-block (16 values) of weight row w_row, to 16-bit values in k order
            const uint8_t* p = sbc + stage * kBCodeStage + w_row * kBCode;
            uint32_t sv = p[w_part] & 0x7fu;   // UE4M3: bit 7 ignored, 0x7F as 0
            if (sv == 0x7fu) sv = 0;
            uint32_t slo, shi;
            basalt::kernels::e4m3x4_f16x2(sv, slo, shi);
            sv = slo & 0xFFFFu;
            if constexpr (BF) {
                const __nv_bfloat16 bv = __float2bfloat16_rn(__half2float(__ushort_as_half((unsigned short) sv)));
                sv = (uint32_t) __bfloat16_as_ushort(bv);
            }
            sv |= sv << 16;
            const uint8_t* cw = p + 4 + 8 * w_part;
            uint32_t d0[4], d1[4];
            if constexpr (BF) {
                e2m1x8_bf16x2(*(const uint32_t*) cw, d0);
                e2m1x8_bf16x2(*(const uint32_t*) (cw + 4), d1);
            } else {
                basalt::kernels::e2m1x8_f16x2(*(const uint32_t*) cw, d0);
                basalt::kernels::e2m1x8_f16x2(*(const uint32_t*) (cw + 4), d1);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                d0[i] = mul16x2(d0[i], sv, BF);
                d1[i] = mul16x2(d1[i], sv, BF);
            }
            // byte j of the 8 code bytes holds value j (low nibble) and value 8 + j (high nibble)
            uint8_t* out = sb16 + w_row * kARow;
            uint4 lo4, hi4;
            lo4.x = __byte_perm(d0[0], d0[1], 0x5410); lo4.y = __byte_perm(d0[2], d0[3], 0x5410);
            lo4.z = __byte_perm(d1[0], d1[1], 0x5410); lo4.w = __byte_perm(d1[2], d1[3], 0x5410);
            hi4.x = __byte_perm(d0[0], d0[1], 0x7632); hi4.y = __byte_perm(d0[2], d0[3], 0x7632);
            hi4.z = __byte_perm(d1[0], d1[1], 0x7632); hi4.w = __byte_perm(d1[2], d1[3], 0x7632);
            *(uint4*) (out + chunk_at(w_row, 2 * w_part)) = lo4;
            *(uint4*) (out + chunk_at(w_row, 2 * w_part + 1)) = hi4;
        }
        __syncthreads();
        if (!live) continue;
        const uint8_t* as = sa + stage * kAStage + warp_m * 64 * kARow;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            unsigned b[4][2];
#pragma unroll
            for (int rp = 0; rp < 2; ++rp) {
                const int n = b_tile_row<SWIGLU>(warp_n, 2 * rp + (lq >> 1)) + l8;
                ldmatrix_x4(b[2 * rp][0], b[2 * rp][1], b[2 * rp + 1][0], b[2 * rp + 1][1],
                            smem_addr(sb16 + n * kARow + chunk_at(n, 2 * kk + (lq & 1))));
            }
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int row = mt * 16 + l8 + 8 * (lq & 1);
                unsigned af[4];
                ldmatrix_x4(af[0], af[1], af[2], af[3], smem_addr(as + row * kARow + chunk_at(row, 2 * kk + (lq >> 1))));
#pragma unroll
                for (int r = 0; r < 4; ++r) mma16<BF>(acc[mt][r], af, b[r][0], b[r][1]);
            }
        }
    }
    cp_wait<0>();
    if (!live) return;

    float4 tail = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (SWIGLU) tail = *(const float4*) (blob + a.tail_off);
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = warp_m * 64 + mt * 16 + group + 8 * h;
            if (t >= nrows) continue;
            if constexpr (SWIGLU) {
                uint16_t* out = a.dst16 + (brow0 + t) * a.ld_dst + rb * 64 + warp_n * 16 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float v0 = swiglu_tail(acc[mt][r][2 * h], acc[mt][r + 2][2 * h], tail);
                    const float v1 = swiglu_tail(acc[mt][r][2 * h + 1], acc[mt][r + 2][2 * h + 1], tail);
                    const __nv_bfloat162 bf2 = __floats2bfloat162_rn(v0, v1);
                    *reinterpret_cast<uint32_t*>(out + 8 * r) = *reinterpret_cast<const uint32_t*>(&bf2);
                }
            } else {
                float* out = a.dst + (brow0 + t) * a.ld_dst + rb * kRows + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r) *(float2*) (out + 8 * r) = make_float2(acc[mt][r][2 * h], acc[mt][r][2 * h + 1]);
            }
        }
}

// blk_off of n experts (n <= 1024): one block, an inclusive scan of each expert's kTok-row blocks
__global__ void plan_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ blk_off) {
    __shared__ int32_t bs[1024];
    const int j = threadIdx.x;
    bs[j] = j < n ? (bounds[j + 1] - bounds[j] + kTok - 1) / kTok : 0;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) {
        const int32_t b = j >= o ? bs[j - o] : 0;
        __syncthreads();
        bs[j] += b;
        __syncthreads();
    }
    if (j < n) blk_off[j + 1] = bs[j];
    if (j == 0) blk_off[0] = 0;
}

// the f16 and the int8 MMA rate of this device, register operands only (usable())
template <bool F16> __global__ void rate_kernel(int iters, unsigned* out) {
    unsigned a[4] = {threadIdx.x, 0u, 0u, 0u}, b0 = 0u, b1 = 0u;
    float cf[8][4] = {};
    int ci[8][4] = {};
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if constexpr (F16)
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(cf[j][0]), "+f"(cf[j][1]), "+f"(cf[j][2]), "+f"(cf[j][3])
                             : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
            else
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+r"(ci[j][0]), "+r"(ci[j][1]), "+r"(ci[j][2]), "+r"(ci[j][3])
                             : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
        }
    }
    float x = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) x += cf[j][0] + (float) ci[j][0];
    if (x == 12345.0f) *out = 1u;
}

template <bool BF> __global__ void rows_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                               uint16_t* __restrict__ dst) {
    const int64_t n = rows * cols;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = x[(i / cols) * ld + i % cols];
        if constexpr (BF) dst[i] = __bfloat16_as_ushort(__float2bfloat16_rn(v));
        else dst[i] = __half_as_ushort(__float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f)));
    }
}

template <bool GATHER, bool SWIGLU, bool BF> void launch(const Args& a, dim3 grid, cudaStream_t s) {
    static std::atomic<bool> configured[64];
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) ck(cudaErrorInvalidDevice, "device range");
    if (!configured[dev].load(std::memory_order_acquire)) {
        ck(cudaFuncSetAttribute(gemm_kernel<GATHER, SWIGLU, BF>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem), "smem");
        configured[dev].store(true, std::memory_order_release);
    }
    gemm_kernel<GATHER, SWIGLU, BF><<<grid, kThreads, kSmem, s>>>(a);
    ck(cudaGetLastError(), "gemm");
}

}  // namespace

bool usable() {
    static std::atomic<int> state[64];   // 0 unknown, 1 yes, 2 no
    if (const char* e = std::getenv("BASALT_ADA_FP4A"); e && *e) return std::atoi(e) != 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int st = state[dev].load(std::memory_order_acquire);
    if (st == 0) {
        cudaDeviceProp p{};
        unsigned* d = nullptr;
        float ms[2] = {0.0f, 0.0f};
        bool ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess && cudaMalloc(&d, 4) == cudaSuccess;
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        ok = ok && cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess;
        const dim3 grid((unsigned) std::max(1, p.multiProcessorCount) * 2);
        for (int pass = 0; ok && pass < 3; ++pass)   // the first pass loads the kernels
            for (int t = 0; ok && t < 2; ++t) {
                cudaEventRecord(e0);
                if (t == 0) rate_kernel<true><<<grid, 256>>>(pass ? 4000 : 10, d);
                else rate_kernel<false><<<grid, 256>>>(pass ? 4000 : 10, d);
                cudaEventRecord(e1);
                ok = cudaEventSynchronize(e1) == cudaSuccess && cudaEventElapsedTime(&ms[t], e0, e1) == cudaSuccess;
            }
        if (e0) cudaEventDestroy(e0);
        if (e1) cudaEventDestroy(e1);
        if (d) cudaFree(d);
        (void) cudaGetLastError();
        // one k32 int8 MMA is 2x the multiply-adds of a k16 f16 MMA: at full rate the two take about the same time,
        // at the GeForce half rate the f16 one takes about twice as long
        const bool full = ok && ms[0] > 0.0f && ms[1] > 0.0f && ms[0] < 1.5f * ms[1];
        basalt::log::info("basalt", "prefill fp4a: f16 tensor cores at %s rate (f16 %.2f ms, int8 %.2f ms)%s",
                          full ? "full" : "half", ms[0], ms[1], full ? ": NVFP4 prompt experts take the W4A16 kernels" : "");
        st = full ? 1 : 2;
        state[dev].store(st, std::memory_order_release);
    }
    return st == 1;
}

void plan_blocks(const int32_t* bounds, int n, int32_t* blk_off, void* stream) {
    if (n > 1024) { basalt::log::error("basalt", "prefill fp4a: %d experts in a plan", n); std::exit(1); }
    plan_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(bounds, n, blk_off);
    ck(cudaGetLastError(), "plan");
}

void rows_to_16(const float* x, int64_t rows, int64_t cols, int64_t ld, uint16_t* dst, bool bf16, void* stream) {
    if (rows <= 0) return;
    const unsigned blocks = (unsigned) std::min<int64_t>(4096, (rows * cols + 255) / 256);
    if (bf16) rows_kernel<true><<<blocks, 256, 0, (cudaStream_t) stream>>>(x, rows, cols, ld, dst);
    else rows_kernel<false><<<blocks, 256, 0, (cudaStream_t) stream>>>(x, rows, cols, ld, dst);
    ck(cudaGetLastError(), "rows");
}

void run_batch(const Batch& b, void* stream) {
    if (b.n <= 0 || b.total_rows <= 0) return;
    if (b.n > kMaxBatch || b.n_embd % 128 || b.ff % 64 || b.ff % kRows) {
        basalt::log::error("basalt", "prefill fp4a: batch of %d experts, widths %d / %d", b.n, b.n_embd, b.ff);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const unsigned blocks = (unsigned) ((b.total_rows + kTok - 1) / kTok + b.n);
    Args gu{};
    for (int j = 0; j < b.n; ++j) gu.blob[j] = b.blob[j];
    gu.w_off = 0; gu.tail_off = b.tail_off; gu.w_cols = b.n_embd; gu.half = b.ff; gu.n = b.n;
    gu.a16 = b.x; gu.bounds = b.bounds; gu.blk_off = b.blk_off; gu.ids = b.ids;
    gu.dst16 = b.h; gu.ld_dst = b.ff;
    const dim3 ggu((unsigned) (2 * b.ff / kRows), blocks, 1);
    if (b.x_bf16) launch<true, true, true>(gu, ggu, s);
    else launch<true, true, false>(gu, ggu, s);
    Args dn = gu;
    dn.w_off = b.down_off; dn.w_cols = b.ff; dn.half = 0; dn.a16 = b.h; dn.ids = nullptr;
    dn.dst16 = nullptr; dn.dst = b.dm; dn.ld_dst = b.n_embd;
    launch<false, false, true>(dn, dim3((unsigned) (b.n_embd / kRows), blocks, 1), s);
}

}  // namespace basalt::prefill::fp4a
#endif   // BASALT_ADA
