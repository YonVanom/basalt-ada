// tests/kernels/ada/ada_e2m1_round_test.cu - Ada port (WS-FP4): the software FP32 -> E2M1 rounding
// (src/prefill/ada_e2m1_round.cuh) that stands in for cvt.rn.satfinite.e2m1x2.f32 in the FP4 quantizers on sm_89,
// against an independent reference on every one of the 2^32 float bit patterns: the nearest of the eight magnitudes
// {0, 0.5, 1, 1.5, 2, 3, 4, 6} by distance, a tie to the even code, above 6 (and inf, NaN) saturating to 6, the input's
// sign bit kept. Then the pair packing (lo in the low nibble) and a table of host-checked values. Exit 77 without a GPU.
#include "prefill/ada_e2m1_round.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

__device__ unsigned ref_code(float x) {
    const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const unsigned s = (__float_as_uint(x) >> 31) ? 8u : 0u;
    const float a = fabsf(x);
    if (isnan(a) || a > 6.0f) return s | 7u;
    unsigned best = 0;
    float bd = a;   // distance to 0
    for (unsigned m = 1; m < 8; ++m) {
        const float d = fabsf(a - mag[m]);   // exact: both on a fine grid near each other
        if (d < bd || (d == bd && (m & 1u) == 0u)) { bd = d; best = m; }
    }
    return s | best;
}

__global__ void sweep(uint32_t hi, unsigned long long* bad, uint32_t* first) {
    const uint32_t bits = (hi << 24) | (blockIdx.x * blockDim.x + threadIdx.x);
    const float x = __uint_as_float(bits);
    if (basalt::prefill::ada::e2m1_rn(x) != ref_code(x)) {
        if (atomicAdd(bad, 1ull) == 0ull) *first = bits;
    }
}

__global__ void pairs(const float* v, int n, unsigned short* out) {
    const int i = threadIdx.x;
    if (i < n) out[i] = basalt::prefill::ada::e2m1x2_rn(v[2 * i], v[2 * i + 1]);
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    unsigned long long* bad = nullptr;
    uint32_t* first = nullptr;
    cudaMalloc(&bad, sizeof *bad);
    cudaMalloc(&first, sizeof *first);
    cudaMemset(bad, 0, sizeof *bad);
    for (uint32_t hi = 0; hi < 256; ++hi) sweep<<<(1u << 24) / 256, 256>>>(hi, bad, first);
    unsigned long long nbad = 0;
    uint32_t fb = 0;
    if (cudaGetLastError() != cudaSuccess || cudaMemcpy(&nbad, bad, sizeof nbad, cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::printf("FAIL: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    cudaMemcpy(&fb, first, sizeof fb, cudaMemcpyDeviceToHost);
    std::printf("all 2^32 floats: %llu mismatches", nbad);
    if (nbad) {
        float f;
        std::memcpy(&f, &fb, 4);
        std::printf(" (first 0x%08x = %g)", fb, f);
    }
    std::printf("\n");
    // (hi, lo) pairs with their expected byte: lo's code in the low nibble
    const float v[] = {0.25f, 0.75f,  1.25f, -1.75f, 2.5f,  3.5f,  5.0f, -7.0f, -0.1f, 6.0f,
                       0.0f,  1e30f,  -2.9f, 0.26f,  4.99f, 5.01f, -0.0f, 1.5f, INFINITY, -INFINITY};
    // codes: 0.25->0 0.75->2 1.25->2 -1.75->0xC 2.5->4 3.5->6 5->6 -7->0xF -0.1->8 6->7 0->0 1e30->7 -2.9->0xD
    // 0.26->1 4.99->6 5.01->7 -0->8 1.5->3 inf->7 -inf->0xF
    const unsigned short want[] = {0x02, 0x2C, 0x46, 0x6F, 0x87, 0x07, 0xD1, 0x67, 0x83, 0x7F};   // (hi << 4) | lo
    const int n = 10;
    float* dv = nullptr;
    unsigned short* dout = nullptr;
    cudaMalloc(&dv, sizeof v);
    cudaMalloc(&dout, sizeof want);
    cudaMemcpy(dv, v, sizeof v, cudaMemcpyHostToDevice);
    pairs<<<1, 32>>>(dv, n, dout);
    unsigned short got[n];
    cudaMemcpy(got, dout, sizeof got, cudaMemcpyDeviceToHost);
    int pbad = 0;
    for (int i = 0; i < n; ++i)
        if (got[i] != want[i]) {
            std::printf("pair %d (%g, %g): got 0x%02x, want 0x%02x\n", i, v[2 * i], v[2 * i + 1], got[i], want[i]);
            ++pbad;
        }
    std::printf("%s\n", nbad || pbad ? "FAIL" : "OK");
    return nbad || pbad ? 1 : 0;
}
