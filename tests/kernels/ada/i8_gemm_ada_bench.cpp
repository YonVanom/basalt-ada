// tests/kernels/ada/i8_gemm_ada_bench.cpp - Ada port (WS-I8): the int8 GEMM (i8::gemm_segmented) at the prompt-chunk
// shapes of Qwen4-35B-A3B on the card it runs on: each int8 product of a layer at T tokens, with the engine's split-K
// workspace (64 MB here), us a call (best of 5 sets of 10 calls, the operands L2-cold between products only as far as
// a chunk's own traffic makes them) and int8 TOPS (2 T N K / time). Not a test: a microbenchmark for tuning.
// Usage: i8_gemm_ada_bench [T ...]   (default 128 256 512 1024 2048 4096)
#include "basalt/prefill/i8_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace i8 = basalt::prefill::i8;

#define CK(x) do { cudaError_t e_ = (x); if (e_) { std::printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

namespace {

struct Shape {
    const char* name;
    int64_t K;
    std::vector<int64_t> rows;
    i8::Epilogue epi;
    int calls;   // launches a chunk (30 GDN layers, 10 QSA layers)
};

std::vector<Shape> shapes() {
    return {
        {"GDN qkv+z", 2048, {8192, 4096}, i8::Epilogue::StoreBF16, 30},
        {"GDN ssm_out", 4096, {2048}, i8::Epilogue::StoreBF16, 30},
        {"QSA q/k/v", 2048, {8192, 512, 512}, i8::Epilogue::StoreBF16, 10},
        {"QSA idx q/k", 2048, {512, 128}, i8::Epilogue::Store, 10},
        {"QSA attn_out", 4096, {2048}, i8::Epilogue::StoreBF16, 10},
        {"shared gate/up", 2048, {512, 512}, i8::Epilogue::StoreBF16, 40},
        {"shared down", 512, {2048}, i8::Epilogue::StoreBF16, 40},
        {"router", 2048, {256}, i8::Epilogue::Store, 40},
    };
}

void fill(void* plane, int64_t rows, int64_t cols, std::mt19937& rng) {
    std::vector<int8_t> c((size_t) (rows * cols));
    for (auto& v : c) v = (int8_t) ((int) (rng() % 255) - 127);
    std::vector<float> sc((size_t) rows, 0.01f);
    CK(cudaMemcpy(plane, c.data(), c.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(i8::plane_scales(plane, rows, cols), sc.data(), sc.size() * 4, cudaMemcpyHostToDevice));
}

std::string route_name(const i8::Route& r) {
    if (r.bt == 0) return "gemv";
    std::string s = std::to_string(r.bt) + "x" + std::to_string(r.br);
    if (r.sk_ctas > 0) s += " sK" + std::to_string(r.sk_ctas);
    if (r.splits > 1) s += " split" + std::to_string(r.splits);
    if (r.persistent) s += " pers";
    return s;
}

}  // namespace

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { std::printf("no CUDA device\n"); return 77; }
    std::vector<int64_t> ts;
    for (int i = 1; i < argc; ++i) ts.push_back(std::atoll(argv[i]));
    if (ts.empty()) ts = {128, 256, 512, 1024, 2048, 4096};
    const int64_t tmax = *std::max_element(ts.begin(), ts.end());
    std::mt19937 rng(3);
    const int64_t kMaxK = 4096, kMaxRows = 12288;
    std::vector<void*> w;
    for (int i = 0; i < 3; ++i) {
        void* p = nullptr;
        CK(cudaMalloc(&p, i8::plane_bytes(kMaxRows, kMaxK)));
        fill(p, kMaxRows, kMaxK, rng);
        w.push_back(p);
    }
    void *act = nullptr, *out = nullptr, *ws = nullptr;
    const size_t ws_bytes = 64ull << 20;
    CK(cudaMalloc(&act, i8::plane_bytes(tmax, kMaxK)));
    CK(cudaMalloc(&out, (size_t) tmax * kMaxRows * 4));
    CK(cudaMalloc(&ws, ws_bytes));
    cudaDeviceProp pr{};
    CK(cudaGetDeviceProperties(&pr, 0));
    std::printf("%s, %d SMs; us a call, int8 TOPS; workspace %zu MB\n", pr.name, pr.multiProcessorCount, ws_bytes >> 20);
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (const int64_t T : ts) {
        double layer_us = 0, ops = 0;
        std::printf("T %lld\n| shape | K | rows | route | us | TOPS |\n", (long long) T);
        std::vector<Shape> list = shapes();
        if (const char* e = std::getenv("BENCH_SHAPE")) {   // one product "K,rows": the planner's calibration
            const long long k = std::atoll(e), r = std::strchr(e, ',') ? std::atoll(std::strchr(e, ',') + 1) : 0;
            if (k <= 0 || k > kMaxK || r <= 0 || r > kMaxRows) { std::printf("BENCH_SHAPE K,rows\n"); return 2; }
            list = {{"custom", k, {r}, i8::Epilogue::StoreBF16, 1}};
        }
        for (const Shape& sh : list) {
            // this K's activation plane: its token scales where a plane of K columns keeps them
            fill(act, T, sh.K, rng);
            std::vector<i8::Segment> sg;
            int64_t ld = 0, off = 0, rows = 0;
            for (int64_t r : sh.rows) ld += r;
            const size_t esz = sh.epi == i8::Epilogue::StoreBF16 ? 2 : 4;
            for (size_t i = 0; i < sh.rows.size(); ++i) {
                sg.push_back({w[i], sh.rows[i], static_cast<char*>(out) + off * esz, ld, i8::plane_scales(w[i], kMaxRows, kMaxK)});
                off += sh.rows[i];
                rows += sh.rows[i];
            }
            const i8::Route rt = i8::route(sg.data(), (int) sg.size(), sh.K, T, sh.epi, ws_bytes);
            auto call = [&] { i8::gemm_segmented(sg.data(), (int) sg.size(), sh.K, act, T, sh.epi, nullptr, ws, ws_bytes); };
            call();
            double best = 1e30;
            for (int set = 0; set < 5; ++set) {
                CK(cudaEventRecord(a));
                for (int r = 0; r < 10; ++r) call();
                CK(cudaEventRecord(b));
                CK(cudaEventSynchronize(b));
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, a, b));
                best = std::min(best, 1e3 * ms / 10);
            }
            const double op = 2.0 * (double) T * (double) rows * (double) sh.K;
            std::string segs;
            for (int64_t r : sh.rows) segs += (segs.empty() ? "" : "+") + std::to_string(r);
            std::printf("| %s | %lld | %s | %s | %.1f | %.0f |\n", sh.name, (long long) sh.K, segs.c_str(),
                        route_name(rt).c_str(), best, op / best / 1e6);
            layer_us += sh.calls * best;
            ops += sh.calls * op;
        }
        std::printf("T %lld: a chunk's int8 products %.2f ms, %.0f TOPS\n\n", (long long) T, layer_us / 1e3, ops / layer_us / 1e6);
    }
    CK(cudaGetLastError());
    return 0;
}
