// tests/kernels/ada/ada_cvt_test.cu - the sm_89 software conversions of ada_cvt.cuh, and the headers that route to them
// (fp4_cvt.cuh, narrow_bf16.cuh), against host tables, on every input:
//   - every byte (two E2M1 codes) through e2m1x8_f16x2 (both the ada:: function and fp4_cvt's), bit for bit;
//   - every byte through narrow_bf16's e2m1x8_bf16x2_via_f16, bit for bit against the f32 value rounded to bf16;
//   - every 16-bit pair of E4M3 codes through e4m3x2_bf16x2 (the f16 route on sm_89), NaNs as NaNs;
//   - e2m1x8_bf16x2_scaled with every UE4M3-range bf16 scale an NVFP4 block uses, against the exact product.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../../../src/kernels/cuda/fp4_cvt.cuh"
#include "basalt/kernels/ada_cvt.cuh"
#include "basalt/kernels/narrow_bf16.cuh"

namespace {

#define CK(x)                                                                                   \
    do {                                                                                        \
        cudaError_t e_ = (x);                                                                   \
        if (e_ != cudaSuccess) {                                                                \
            std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            return 1;                                                                           \
        }                                                                                       \
    } while (0)

__global__ void e2m1_kernel(uint32_t* out_ada, uint32_t* out_fp4, uint32_t* out_bf16) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;   // 64 words cover the 256 bytes
    if (i >= 64) return;
    const uint32_t w = (4 * i) | ((4 * i + 1) << 8) | ((4 * i + 2) << 16) | ((4 * i + 3) << 24);
    uint32_t a[4], b[4], c[4];
    basalt::kernels::ada::e2m1x8_f16x2(w, a);
    basalt::kernels::e2m1x8_f16x2(w, b);
    basalt::kernels::e2m1x8_bf16x2_via_f16(w, c);
    for (int j = 0; j < 4; ++j) {
        out_ada[4 * i + j] = a[j];
        out_fp4[4 * i + j] = b[j];
        out_bf16[4 * i + j] = c[j];
    }
}

__global__ void e4m3_kernel(uint32_t* out) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 65536) return;
    out[i] = basalt::kernels::e4m3x2_bf16x2(i);
}

__global__ void scaled_kernel(const uint32_t* scales, int n_scales, uint32_t* out) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;   // (scale, word)
    if (i >= (uint32_t) n_scales * 64) return;
    const uint32_t s = scales[i / 64], k = i % 64;
    const uint32_t w = (4 * k) | ((4 * k + 1) << 8) | ((4 * k + 2) << 16) | ((4 * k + 3) << 24);
    uint32_t h[4];
    basalt::kernels::e2m1x8_bf16x2_scaled(w, s, h);
    for (int j = 0; j < 4; ++j) out[4 * i + j] = h[j];
}

float e2m1_value(uint32_t c) {
    static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = mag[c & 7];
    return (c & 8) ? -v : v;
}
uint16_t f16_bits_exact(float v) {   // the values here are exact in f16 and in its normal range (or zero)
    if (v == 0.0f) return std::signbit(v) ? 0x8000 : 0x0000;
    uint32_t u;
    std::memcpy(&u, &v, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int e = (int) ((u >> 23) & 0xFF) - 127 + 15;
    const uint32_t m = (u >> 13) & 0x3FFu;
    return (uint16_t) (s | ((uint32_t) e << 10) | m);
}
uint16_t bf16_bits_exact(float v) {   // exact in bf16 (no rounding needed); checked by the caller
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return (uint16_t) (u >> 16);
}
float bf16_value(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float v;
    std::memcpy(&v, &u, 4);
    return v;
}
float e4m3_value(uint32_t c, bool& nan) {   // OCP E4M3: bias 7, no infinities, 0x7F / 0xFF are NaN
    nan = (c & 0x7F) == 0x7F;
    const uint32_t s = c & 0x80, e = (c >> 3) & 0xF, m = c & 7;
    const float v = e == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.0f + m / 8.0f, (int) e - 7);
    return s ? -v : v;
}

}  // namespace

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    std::printf("device %s, sm_%d%d\n", prop.name, prop.major, prop.minor);
    long bad = 0;

    // 1. every byte of E2M1 codes
    uint32_t *d_a, *d_b, *d_c;
    CK(cudaMalloc(&d_a, 256 * 4));
    CK(cudaMalloc(&d_b, 256 * 4));
    CK(cudaMalloc(&d_c, 256 * 4));
    e2m1_kernel<<<1, 64>>>(d_a, d_b, d_c);
    CK(cudaGetLastError());
    std::vector<uint32_t> a(256), b(256), c(256);
    CK(cudaMemcpy(a.data(), d_a, 256 * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), d_b, 256 * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(c.data(), d_c, 256 * 4, cudaMemcpyDeviceToHost));
    for (uint32_t byte = 0; byte < 256; ++byte) {
        const float lo = e2m1_value(byte & 0xF), hi = e2m1_value(byte >> 4);
        const uint32_t want_f16 = f16_bits_exact(lo) | ((uint32_t) f16_bits_exact(hi) << 16);
        const uint32_t want_bf16 = bf16_bits_exact(lo) | ((uint32_t) bf16_bits_exact(hi) << 16);
        if (a[byte] != want_f16 || b[byte] != want_f16 || c[byte] != want_bf16) {
            if (bad < 10)
                std::printf("E2M1 byte 0x%02x: ada %08x fp4_cvt %08x (want %08x), bf16 %08x (want %08x)\n", byte, a[byte],
                            b[byte], want_f16, c[byte], want_bf16);
            ++bad;
        }
    }
    std::printf("E2M1 -> f16x2 / bf16x2: 256 bytes, %ld wrong\n", bad);

    // 2. every pair of E4M3 codes to bf16x2
    long bad8 = 0;
    uint32_t* d_e;
    CK(cudaMalloc(&d_e, 65536 * 4));
    e4m3_kernel<<<256, 256>>>(d_e);
    CK(cudaGetLastError());
    std::vector<uint32_t> e(65536);
    CK(cudaMemcpy(e.data(), d_e, 65536 * 4, cudaMemcpyDeviceToHost));
    for (uint32_t x = 0; x < 65536; ++x) {
        for (int half = 0; half < 2; ++half) {
            const uint32_t code = (x >> (8 * half)) & 0xFF;
            bool nan = false;
            const float v = e4m3_value(code, nan);
            const uint16_t got = (uint16_t) (e[x] >> (16 * half));
            const bool ok = nan ? std::isnan(bf16_value(got)) : (got == bf16_bits_exact(v));
            if (!ok) {
                if (bad8 < 10) std::printf("E4M3 0x%02x -> bf16 %04x (want %04x)\n", code, got, bf16_bits_exact(v));
                ++bad8;
            }
        }
    }
    std::printf("E4M3 -> bf16x2: 65536 pairs, %ld wrong\n", bad8);

    // 3. scaled E2M1 with every positive finite E4M3 value as a bf16 scale (the UE4M3 block scales), both halves
    std::vector<uint32_t> scales;
    for (uint32_t code = 1; code < 0x7F; ++code) {
        bool nan = false;
        const float s = e4m3_value(code, nan);
        const uint16_t sb = bf16_bits_exact(s);
        scales.push_back(sb | ((uint32_t) sb << 16));
    }
    const int ns = (int) scales.size();
    uint32_t *d_s, *d_o;
    CK(cudaMalloc(&d_s, ns * 4));
    CK(cudaMalloc(&d_o, (size_t) ns * 256 * 4));
    CK(cudaMemcpy(d_s, scales.data(), ns * 4, cudaMemcpyHostToDevice));
    scaled_kernel<<<(ns * 64 + 255) / 256, 256>>>(d_s, ns, d_o);
    CK(cudaGetLastError());
    std::vector<uint32_t> o((size_t) ns * 256);
    CK(cudaMemcpy(o.data(), d_o, o.size() * 4, cudaMemcpyDeviceToHost));
    long bads = 0;
    for (int si = 0; si < ns; ++si) {
        const float s = bf16_value((uint16_t) scales[si]);
        for (uint32_t byte = 0; byte < 256; ++byte) {
            for (int half = 0; half < 2; ++half) {
                const float want = e2m1_value((byte >> (4 * half)) & 0xF) * s;   // exact in f32 and in bf16
                const uint16_t got = (uint16_t) (o[(size_t) si * 256 + byte] >> (16 * half));
                if (bf16_value(got) != want || std::signbit(bf16_value(got)) != std::signbit(want)) {
                    if (bads < 10) std::printf("scaled byte 0x%02x half %d scale %g: %04x want %g\n", byte, half, s, got, want);
                    ++bads;
                }
            }
        }
    }
    std::printf("E2M1 x bf16 scale: %d scales x 512 codes, %ld wrong\n", ns, bads);

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    cudaFree(d_e);
    cudaFree(d_s);
    cudaFree(d_o);
    const bool ok = bad == 0 && bad8 == 0 && bads == 0;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
