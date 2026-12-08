// tests/kernels/ada/w8a8_head_window_test.cpp - Ada port (WS-I8): the int8 head (w8a8_head) of a verify window wider
// than the GEMV's 8 columns runs the Ada GEMM (i8_gemm.cu's ada_gemm_kernel); its logits must be the bits the GEMV gives
// for each column alone (the head's contract: a row's scores do not depend on the window), and the CPU reference's
// (exact int32 dot, (float) sum * s_token * s_row) for sampled rows. Qwen4-35B-A3B's head: 2048 inputs, 248320 rows.
// Windows of 9, 12 and 16 columns.
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/prefill/i8_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace i8 = basalt::prefill::i8;
namespace bk = basalt::kernels;

#define CK(x) do { cudaError_t e_ = (x); if (e_) { std::printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { std::printf("skip: no CUDA device\n"); return 77; }
    constexpr int kIn = 2048, kOut = 248320, kMaxCols = 16;
    std::mt19937 rng(12);
    std::normal_distribution<float> nd(0.f, 1.f);
    // the head plane: rows of random floats rounded by i8::quantize, one slice at a time
    void* plane = nullptr;
    float* wf = nullptr;
    const int slice = 8192;
    CK(cudaMalloc(&plane, i8::plane_bytes(kOut, kIn)));
    CK(cudaMalloc(&wf, (size_t) slice * kIn * 4));
    std::vector<float> h((size_t) slice * kIn);
    for (int r0 = 0; r0 < kOut; r0 += slice) {
        const int rows = std::min(slice, kOut - r0);
        for (size_t i = 0; i < (size_t) rows * kIn; ++i) h[i] = nd(rng);
        CK(cudaMemcpy(wf, h.data(), (size_t) rows * kIn * 4, cudaMemcpyHostToDevice));
        i8::quantize_into(wf, i8::In::F32, rows, kIn, kIn, static_cast<int8_t*>(plane) + (size_t) r0 * kIn,
                          i8::plane_scales(plane, kOut, kIn) + r0, nullptr);
    }
    CK(cudaFree(wf));
    std::vector<int8_t> wc((size_t) kOut * kIn);
    std::vector<float> wsc(kOut);
    CK(cudaMemcpy(wc.data(), plane, wc.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(wsc.data(), i8::plane_scales(plane, kOut, kIn), wsc.size() * 4, cudaMemcpyDeviceToHost));
    float *x = nullptr, *yw = nullptr, *yc = nullptr;
    CK(cudaMalloc(&x, (size_t) kMaxCols * kIn * 4));
    CK(cudaMalloc(&yw, (size_t) kMaxCols * kOut * 4));
    CK(cudaMalloc(&yc, (size_t) kMaxCols * kOut * 4));
    // two activation buffers: the window's plane and the one-column planes are keyed apart
    float *key_w = nullptr, *key_c = nullptr;
    CK(cudaMalloc(&key_w, 16));
    CK(cudaMalloc(&key_c, 16));
    int bad = 0;
    for (const int cols : {9, 12, 16}) {
        std::vector<float> xh((size_t) cols * kIn);
        for (auto& v : xh) v = nd(rng) * (1.0f + (float) (rng() % 8));
        CK(cudaMemcpy(x, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice));
        const i8::Segment s{plane, kOut, yw, kOut, nullptr};
        const i8::Route rt = i8::route(&s, 1, kIn, cols, i8::Epilogue::Store, 0);
        CK(cudaMemset(yw, 0xff, (size_t) kMaxCols * kOut * 4));
        CK(cudaMemset(yc, 0xff, (size_t) kMaxCols * kOut * 4));
        bk::w8a8_quantize(x, key_w, kIn, cols, nullptr);
        bk::w8a8_head(plane, kIn, kOut, key_w, cols, yw, nullptr);
        for (int c = 0; c < cols; ++c) {
            bk::w8a8_quantize(x + (size_t) c * kIn, key_c, kIn, 1, nullptr);
            bk::w8a8_head(plane, kIn, kOut, key_c, 1, yc + (size_t) c * kOut, nullptr);
        }
        CK(cudaDeviceSynchronize());
        std::vector<float> hw((size_t) cols * kOut), hc((size_t) cols * kOut);
        CK(cudaMemcpy(hw.data(), yw, hw.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hc.data(), yc, hc.size() * 4, cudaMemcpyDeviceToHost));
        int64_t differ = 0;
        for (size_t i = 0; i < hw.size(); ++i) differ += std::memcmp(&hw[i], &hc[i], 4) != 0;
        // the CPU reference for sampled rows of every column, from the window plane's codes and scales (the head's own
        // scratch: re-quantize on the host exactly as w8a8_quantize_kernel does)
        int64_t cpu_differ = 0, checked = 0;
        for (int c = 0; c < cols; ++c) {
            const float* xr = xh.data() + (size_t) c * kIn;
            float amax = 0.0f;
            for (int k = 0; k < kIn; ++k) amax = std::max(amax, std::fabs(xr[k]));
            const float sa = amax / 127.0f, inv = sa > 0.0f ? 1.0f / sa : 0.0f;
            std::vector<int8_t> q(kIn);
            for (int k = 0; k < kIn; ++k) q[k] = (int8_t) std::max(-127, std::min(127, (int) std::nearbyint(xr[k] * inv)));
            for (int i = 0; i < 2000; ++i) {
                const int r = i < 128 ? i : i < 256 ? kOut - 256 + i : (int) (rng() % (uint32_t) kOut);
                const int8_t* w = wc.data() + (size_t) r * kIn;
                int32_t sum = 0;
                for (int k = 0; k < kIn; ++k) sum += (int32_t) q[k] * (int32_t) w[k];
                float v = (float) sum;
                v = v * sa;
                v = v * wsc[(size_t) r];
                cpu_differ += std::memcmp(&v, &hw[(size_t) c * kOut + r], 4) != 0;
                ++checked;
            }
        }
        const bool ok = differ == 0 && cpu_differ == 0 && rt.bt != 0;
        bad += !ok;
        std::printf("%s   w8a8_head: a window of %d columns (%s %dx%d) vs each column alone (the GEMV): %lld of %lld logits "
                    "differ; vs the CPU reference: %lld of %lld sampled logits differ\n",
                    ok ? "ok" : "FAIL", cols, rt.bt != 0 ? "GEMM tile" : "GEMV, NOT THE GEMM", rt.bt, rt.br, (long long) differ,
                    (long long) hw.size(), (long long) cpu_differ, (long long) checked);
    }
    CK(cudaFree(plane)); CK(cudaFree(x)); CK(cudaFree(yw)); CK(cudaFree(yc)); CK(cudaFree(key_w)); CK(cudaFree(key_c));
    std::printf(bad ? "FAILED\n" : "all passed\n");
    return bad ? 1 : 0;
}
