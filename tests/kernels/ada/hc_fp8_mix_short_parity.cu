// tests/kernels/ada/hc_fp8_mix_short_parity.cu - Ada (sm_89) WS-HCS: the short hyper-connection read at the 2048-wide
// shape (hc_fp8_mix.cu, Route::Short: combine_short_ada, down_short_ada with the segment reduction in its last CTA,
// up_short_ada quantizing the rank vector) against the four-kernel encoded route (Route::EncodedPlain:
// combine_stream_encode, down_small_ada, finish_small_down, grouped_up_kernel), bit for bit:
//   - the transposed-MMA probe: sm_89's mma.sync m16n8k16 f16 (FP32 accumulate) k block of the read (two MMAs, the
//     first from zero) gives every element of A B the same bits as the element of B^T A^T, on E4M3 values (random,
//     tiny, one large product among tiny ones, large opposite products, equal magnitudes with random signs); and the
//     probe is sensitive: another k order changes a fifth of the elements
//   - every combine mode (none, block, parts) with and without the injection rows, out of place and in place, at the
//     decode widths T 1..8 and the batch widths to the short read's limit (64: every width to 17, then the tile edges
//     and a few between), on random data and on adversarial data (zero rows, one huge spike among tiny values,
//     saturated gates, an infinite block output and the NaNs it makes, near-epsilon rows, all-equal rows, a second
//     weight set with large codes); every output the engine reads (R_out, mixed, inject_out) compared, the two sides
//     starting from different poison, and every row past the window checked untouched;
//   - the dispatch (hc_fp8_mix_read) against the route it takes (the short read to hc_fp8_mix_internal::kShortColumns
//     tokens), and with BASALT_HC_READ=old against the encoded route;
//   - 128 consecutive in-place reads (each reads the R the previous one wrote) captured in a graph, replayed three
//     times, on each route, against the same reads one at a time, at T 1, 2, 4, 8, 16, 33, 64 (the reductions' ticket
//     counters must return to zero after every read);
//   - the short read beside a kernel that holds most SMs (its CTAs run a few at a time): same bits.
// With --bench: us per read, old (four kernels) and new (short), 48 consecutive reads in a graph, weights hot in L2 and
// cold (the reads cycle through 24 weight sets, more than L2 holds), modes none (in place, as gr_read), block and parts
// (inject on), T 1, 2, 4, 8, 16, 32 by default; old and new alternated (ABAB, --pairs N pairs, default 7), each the
// median of --reps graph replays; the medians of the pairs are reported, with the GPU's utilization (nvidia-smi, after
// 100 ms idle) before each pair. Exit 77 without sm_89.
//
//     build/hc_fp8_mix_short_parity [--bench | --bench-only] [--reps N] [--pairs N] [--widths 1,2,..] [--cold 0|1]
//                                    [--mode none|block|parts]
#include "../../../src/models/qwen4exp/kernels/hc_fp8_mix_internal.hpp"
#include "basalt/core/cuda_cc.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define CK(x)                                                                                                      \
    do {                                                                                                           \
        const cudaError_t e_ = (x);                                                                                \
        if (e_ != cudaSuccess) {                                                                                   \
            std::printf("CUDA error %s at %s:%d: %s\n", cudaGetErrorString(e_), __FILE__, __LINE__, #x);           \
            std::exit(1);                                                                                          \
        }                                                                                                          \
    } while (0)

#if !BASALT_ADA
int main() {
    std::printf("hc_fp8_mix_short_parity: an Ada (sm_89) build only\n");
    return 77;
}
#else

namespace basalt::kernels::hcs_test {

namespace hi = hc_fp8_mix_internal;
constexpr int H = hi::kWidth, S4 = hi::kStreams, D = hi::kTotal, LR = hi::kRank, CKP = 8;
constexpr int TM = 80;          // rows in the buffers: the widest window tested
constexpr int kColdSets = 24;   // more weight bytes than L2 holds

enum class Mode { None, Block, Parts };
const char* mode_name(Mode m) { return m == Mode::None ? "none" : m == Mode::Block ? "block" : "parts"; }

uint16_t bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

struct HostWeights {
    std::vector<uint8_t> dc, uc;
    std::vector<uint16_t> ds, us;
};
struct HostInputs {
    std::vector<float> R, bo, parts, cw, shared, inj, wn;
    std::vector<uint16_t> winj;
};

// random E4M3 codes (no NaN code 0x7f / 0xff) and BF16 row scales of magnitude `scale`
void random_weights(std::mt19937& rng, int rows, int cols, float scale, HostWeights& w, bool down) {
    std::uniform_int_distribution<int> code(0, 253);
    std::uniform_real_distribution<float> sc(.5f, 1.5f);
    auto& c = down ? w.dc : w.uc;
    auto& s = down ? w.ds : w.us;
    c.resize((size_t) rows * cols);
    s.resize(rows);
    for (auto& x : c) {
        int v = code(rng);
        if ((v & 0x7f) == 0x7f) v ^= 1;
        x = (uint8_t) v;
    }
    for (auto& x : s) x = bf16_bits(scale * sc(rng));
}

template <class T>
T* upload(const std::vector<T>& v) {
    T* p = nullptr;
    CK(cudaMalloc(&p, v.size() * sizeof(T)));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

struct DevWeights {
    uint8_t *dc, *uc;
    uint16_t *ds, *us;
};
struct Dev {
    float *R, *Rw, *bo, *parts, *cw, *shared, *inj, *wn, *Rout, *mixed, *injout;
    uint16_t* winj;
};

void upload_inputs(const HostInputs& in, Dev& d) {
    const auto put = [](float* p, const std::vector<float>& v) {
        CK(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    };
    put(d.R, in.R);
    put(d.bo, in.bo);
    put(d.parts, in.parts);
    put(d.cw, in.cw);
    put(d.shared, in.shared);
    put(d.inj, in.inj);
    put(d.wn, in.wn);
    CK(cudaMemcpy(d.winj, in.winj.data(), in.winj.size() * 2, cudaMemcpyHostToDevice));
}

HcFusedArgs args(const Dev& d, const DevWeights& w, int T, Mode mode, bool inject, bool in_place) {
    HcFusedArgs a;
    a.T = T;
    a.n_embd = H;
    a.R = in_place ? d.Rw : d.R;
    a.R_out = in_place ? d.Rw : d.Rout;
    a.apply = mode != Mode::None;
    a.bo_prev = d.bo;
    if (mode == Mode::Parts) {
        a.c_parts = d.parts;
        a.c_w = d.cw;
        a.c_shared = d.shared;
        a.c_k = CKP;
    }
    a.inj_prev = d.inj;
    a.w_norm = d.wn;
    a.w_down = reinterpret_cast<const uint16_t*>(w.dc);
    a.w_up = reinterpret_cast<const uint16_t*>(w.uc);
    a.w_inject = inject ? d.winj : nullptr;
    a.eps = 1e-6f;
    a.inject_out = d.injout;
    a.mixed = d.mixed;
    return a;
}

// 0: the dispatch (hc_fp8_mix_read), 1: the four-kernel encoded route, 2: the short read
enum Path { kDispatch, kOld, kNew };
const char* path_name(int p) { return p == kDispatch ? "dispatch" : p == kOld ? "old" : "short"; }

void read_path(const HcFusedArgs& a, int path, cudaStream_t st) {
    const bool ok = path == kDispatch ? hc_fp8_mix_read(a, st)
                                      : hi::read_on(a, path == kOld ? hi::Route::EncodedPlain : hi::Route::Short, st);
    if (!ok) {
        std::printf("the read was refused\n");
        std::exit(1);
    }
    CK(cudaGetLastError());
}

// wait for `st` with a watchdog: a hang (a deadlocked grid) fails the test instead of the ctest timeout
void sync_or_die(cudaStream_t st, const char* what) {
    const auto start = std::chrono::steady_clock::now();
    for (;;) {
        const cudaError_t e = cudaStreamQuery(st);
        if (e == cudaSuccess) return;
        if (e != cudaErrorNotReady) CK(e);
        if (std::chrono::steady_clock::now() - start > std::chrono::seconds(20)) {
            std::printf("FAIL %s: the stream did not finish in 20 s (deadlock?)\n", what);
            std::exit(1);
        }
    }
}

struct Out {
    std::vector<float> Rout, mixed, inject;   // the whole buffers (TM rows)
};

cudaStream_t g_st;

// the rows a read of T tokens is checked on: its window and 32 rows past it
int rows_of(int T) { return std::min(TM, T + 32); }

void poison(const Dev& d, uint8_t p, int T) {
    const size_t n = rows_of(T);
    CK(cudaMemset(d.Rout, p, n * D * 4));
    CK(cudaMemset(d.mixed, p, n * H * 4));
    CK(cudaMemset(d.injout, p, n * S4 * 4));
    CK(cudaMemcpy(d.Rw, d.R, n * D * 4, cudaMemcpyDeviceToDevice));
    CK(cudaDeviceSynchronize());
}

Out fetch(const Dev& d, bool in_place, int T) {
    CK(cudaDeviceSynchronize());
    Out o;
    const size_t n = rows_of(T);
    o.Rout.resize(n * D);
    o.mixed.resize(n * H);
    o.inject.resize(n * S4);
    CK(cudaMemcpy(o.Rout.data(), in_place ? d.Rw : d.Rout, o.Rout.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o.mixed.data(), d.mixed, o.mixed.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o.inject.data(), d.injout, o.inject.size() * 4, cudaMemcpyDeviceToHost));
    return o;
}

Out run(const Dev& d, const DevWeights& w, int T, Mode mode, bool inject, bool in_place, int path, uint8_t p) {
    poison(d, p, T);
    read_path(args(d, w, T, mode, inject, in_place), path, g_st);
    sync_or_die(g_st, path_name(path));
    return fetch(d, in_place, T);
}

// values in the window that differ in bits (R_out, mixed, inject_out), and values past the window not still `pa` / `pb`
struct Diff {
    size_t r = 0, mixed = 0, inject = 0, past = 0;
    size_t total() const { return r + mixed + inject + past; }
};
size_t ne(const float* a, const float* b, size_t n) {
    size_t k = 0;
    for (size_t i = 0; i < n; ++i) k += std::memcmp(a + i, b + i, 4) != 0;
    return k;
}
size_t not_poison(const std::vector<float>& v, size_t from, uint8_t p) {
    size_t k = 0;
    const auto* b = reinterpret_cast<const uint8_t*>(v.data());
    for (size_t i = from * 4; i < v.size() * 4; ++i) k += b[i] != p;
    return k;
}
// `a` started from poison pa, `b` from pb; in place, R past the window is the input R in both
Diff compare(const Out& a, const Out& b, int T, bool inject, bool in_place, uint8_t pa, uint8_t pb) {
    Diff x;
    x.r = ne(a.Rout.data(), b.Rout.data(), (size_t) T * D);
    x.mixed = ne(a.mixed.data(), b.mixed.data(), (size_t) T * H);
    if (inject) x.inject = ne(a.inject.data(), b.inject.data(), (size_t) T * S4);
    if (in_place)
        x.past += ne(a.Rout.data() + (size_t) T * D, b.Rout.data() + (size_t) T * D, a.Rout.size() - (size_t) T * D);
    else
        x.past += not_poison(a.Rout, (size_t) T * D, pa) + not_poison(b.Rout, (size_t) T * D, pb);
    x.past += not_poison(a.mixed, (size_t) T * H, pa) + not_poison(b.mixed, (size_t) T * H, pb);
    x.past += not_poison(a.inject, (size_t) T * S4, pa) + not_poison(b.inject, (size_t) T * S4, pb);
    if (!inject) x.past += not_poison(a.inject, 0, pa) + not_poison(b.inject, 0, pb);
    return x;
}

// `n` in-place reads in a row (parts, inject) on `path`: one at a time, or captured in a graph replayed `replays` times
// (R reset before each replay); the last replay's outputs
Out chain(const Dev& d, const DevWeights& w, int T, int path, int n, bool graph, int replays = 1) {
    poison(d, 0x5a, T);
    const HcFusedArgs a = args(d, w, T, Mode::Parts, true, true);
    if (!graph) {
        for (int i = 0; i < n; ++i) read_path(a, path, g_st);
        sync_or_die(g_st, "chain");
        return fetch(d, true, T);
    }
    cudaGraph_t g;
    cudaGraphExec_t e;
    CK(cudaStreamBeginCapture(g_st, cudaStreamCaptureModeRelaxed));
    for (int i = 0; i < n; ++i) read_path(a, path, g_st);
    CK(cudaStreamEndCapture(g_st, &g));
    CK(cudaGraphInstantiate(&e, g, 0));
    for (int r = 0; r < replays; ++r) {
        CK(cudaMemcpyAsync(d.Rw, d.R, (size_t) rows_of(T) * D * 4, cudaMemcpyDeviceToDevice, g_st));
        CK(cudaGraphLaunch(e, g_st));
        sync_or_die(g_st, "graph chain");
    }
    CK(cudaGraphExecDestroy(e));
    CK(cudaGraphDestroy(g));
    return fetch(d, true, T);
}

// holds `blocks` SMs (99 KiB of shared memory each, so one CTA an SM) for about `ms` milliseconds
__global__ void hog_kernel(long long cycles) {
    extern __shared__ unsigned char hog_storage[];
    const long long start = clock64();
    while (clock64() - start < cycles) {
        if (threadIdx.x == 0) hog_storage[0] = 1;
    }
}

// ---- the transposed-MMA probe ---------------------------------------------------------------------------------------

// the read's k block (hc_fp8_mix.cu ada_k32_block on f16 fragments): D (16 x 8) = A (16 x 32) B (32 x 8), A row-major
// [16][32] f16 bits, B as its 8 columns [8][32]
__device__ void probe_block(const uint16_t* A, const uint16_t* B, float* D, int lane) {
    const int g = lane / 4, q = lane % 4;
    const auto pk = [](uint16_t lo, uint16_t hi) { return (unsigned) lo | ((unsigned) hi << 16); };
    float d[4];
    for (int half = 0; half < 2; ++half) {
        const int k0 = half * 16;
        const unsigned a0 = pk(A[g * 32 + k0 + 2 * q], A[g * 32 + k0 + 2 * q + 1]);
        const unsigned a1 = pk(A[(g + 8) * 32 + k0 + 2 * q], A[(g + 8) * 32 + k0 + 2 * q + 1]);
        const unsigned a2 = pk(A[g * 32 + k0 + 8 + 2 * q], A[g * 32 + k0 + 8 + 2 * q + 1]);
        const unsigned a3 = pk(A[(g + 8) * 32 + k0 + 8 + 2 * q], A[(g + 8) * 32 + k0 + 8 + 2 * q + 1]);
        const unsigned b0 = pk(B[g * 32 + k0 + 2 * q], B[g * 32 + k0 + 2 * q + 1]);
        const unsigned b1 = pk(B[g * 32 + k0 + 8 + 2 * q], B[g * 32 + k0 + 8 + 2 * q + 1]);
        if (half == 0)
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                         "{%10,%10,%10,%10};\n"
                         : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.0F));
        else
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                         "{%0,%1,%2,%3};\n"
                         : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    D[g * 8 + 2 * q] = d[0];
    D[g * 8 + 2 * q + 1] = d[1];
    D[(g + 8) * 8 + 2 * q] = d[2];
    D[(g + 8) * 8 + 2 * q + 1] = d[3];
}

// trial t: X [16][32] (tokens), W [16][32] (rank rows): D1 = X W[0..7]^T (down_small_ada's form), D2 = W X[0..7]^T
// (down_short_ada's form)
__global__ void probe_kernel(const uint16_t* X, const uint16_t* W, float* D1, float* D2, int n) {
    const int t = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (t >= n) return;
    probe_block(X + (size_t) t * 512, W + (size_t) t * 512, D1 + (size_t) t * 128, lane);
    probe_block(W + (size_t) t * 512, X + (size_t) t * 512, D2 + (size_t) t * 128, lane);
}

bool transposed_mma_probe() {
    constexpr int n = 1 << 16;
    std::mt19937 rng(7);
    std::vector<uint16_t> e4m3_f16(256);   // every E4M3 code as f16 bits (the NaN codes as zero: never a weight)
    for (int c = 0; c < 256; ++c) {
        const int sign = c >> 7, e = (c >> 3) & 15, m = c & 7;
        const float v = (e == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.F + m / 8.F, e - 7)) * (sign ? -1.F : 1.F);
        e4m3_f16[c] = (c & 0x7f) == 0x7f ? 0 : __half_as_ushort(__float2half_rn(v));
    }
    std::vector<uint16_t> X((size_t) n * 512), W((size_t) n * 512);
    std::uniform_int_distribution<int> code(0, 255), small(0, 40), pos(0, 31), style(0, 4);
    for (int t = 0; t < n; ++t) {
        const int st = style(rng);
        uint16_t* x = X.data() + (size_t) t * 512;
        uint16_t* w = W.data() + (size_t) t * 512;
        for (int i = 0; i < 512; ++i) {
            int cx = code(rng), cw = code(rng);
            if (st == 1) cx = (cx & 0x80) | small(rng);   // tiny activations
            if (st == 2 && i % 32 != pos(rng)) cx = (cx & 0x80) | small(rng), cw = (cw & 0x80) | small(rng);
            x[i] = e4m3_f16[cx];
            w[i] = e4m3_f16[cw];
        }
        if (st == 3)   // two large opposite products a row among the rest
            for (int r = 0; r < 16; ++r) x[r * 32 + pos(rng)] = e4m3_f16[0x7e], x[r * 32 + pos(rng)] = e4m3_f16[0xfe];
        if (st == 4)   // equal magnitudes, random signs: exact cancellations
            for (int i = 0; i < 512; ++i) {
                x[i] = e4m3_f16[(code(rng) & 0x80) | 0x40];
                w[i] = e4m3_f16[(code(rng) & 0x80) | 0x38 | (code(rng) & 7)];
            }
    }
    uint16_t *dx, *dw;
    float *d1, *d2;
    CK(cudaMalloc(&dx, X.size() * 2));
    CK(cudaMalloc(&dw, W.size() * 2));
    CK(cudaMalloc(&d1, (size_t) n * 128 * 4));
    CK(cudaMalloc(&d2, (size_t) n * 128 * 4));
    const auto run_probe = [&](std::vector<float>& D1, std::vector<float>& D2) {
        CK(cudaMemcpy(dx, X.data(), X.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dw, W.data(), W.size() * 2, cudaMemcpyHostToDevice));
        probe_kernel<<<n / 8, 256>>>(dx, dw, d1, d2, n);
        CK(cudaGetLastError());
        D1.resize((size_t) n * 128);
        D2.resize((size_t) n * 128);
        CK(cudaMemcpy(D1.data(), d1, D1.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(D2.data(), d2, D2.size() * 4, cudaMemcpyDeviceToHost));
    };
    std::vector<float> D1, D2, P1, P2;
    run_probe(D1, D2);
    size_t diff = 0, compared = 0;
    for (int t = 0; t < n; ++t)   // D1[token i][row j] against D2[row j][token i], tokens 0..7
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 8; ++j, ++compared)
                diff += std::memcmp(&D1[(size_t) t * 128 + i * 8 + j], &D2[(size_t) t * 128 + j * 8 + i], 4) != 0;
    // sensitivity: k reversed inside each 16-wide half of every row (the same products, another summation order)
    for (size_t r = 0; r < X.size() / 16; ++r)
        for (int k = 0; k < 8; ++k) {
            std::swap(X[r * 16 + k], X[r * 16 + 15 - k]);
            std::swap(W[r * 16 + k], W[r * 16 + 15 - k]);
        }
    run_probe(P1, P2);
    size_t order = 0;
    for (size_t i = 0; i < D1.size(); ++i) order += std::memcmp(&D1[i], &P1[i], 4) != 0;
    CK(cudaFree(dx));
    CK(cudaFree(dw));
    CK(cudaFree(d1));
    CK(cudaFree(d2));
    const bool ok = diff == 0 && order > 0;
    std::printf("%s transposed-MMA probe: %zu elements of A B against B^T A^T, %zu differ in bits; another k order "
                "changes %zu of %zu (the probe sees order)\n", ok ? "ok  " : "FAIL", compared, diff, order, D1.size());
    return ok;
}

// ---- timing ---------------------------------------------------------------------------------------------------------

struct TimedGraph {
    cudaGraphExec_t exec{};
    int n = 0;
};

template <class F>
TimedGraph capture(cudaStream_t st, int n, F&& body) {
    cudaGraph_t g;
    TimedGraph t;
    t.n = n;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
    body();
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&t.exec, g, 0));
    CK(cudaGraphDestroy(g));
    for (int i = 0; i < 3; ++i) CK(cudaGraphLaunch(t.exec, st));
    CK(cudaStreamSynchronize(st));
    return t;
}

// us per read: the median of `reps` replays
double time_graph(const TimedGraph& t, cudaStream_t st, int reps) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    CK(cudaGraphLaunch(t.exec, st));
    std::vector<float> ms;
    for (int r = 0; r < reps; ++r) {
        CK(cudaEventRecord(a, st));
        CK(cudaGraphLaunch(t.exec, st));
        CK(cudaEventRecord(b, st));
        CK(cudaEventSynchronize(b));
        float x;
        CK(cudaEventElapsedTime(&x, a, b));
        ms.push_back(x);
    }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2] * 1e3 / t.n;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// the GPU's utilization (%) after 100 ms without our work, from nvidia-smi (-1 when it cannot be read)
int gpu_utilization() {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    FILE* f = popen("nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i 0 2>/dev/null", "r");
    if (f == nullptr) return -1;
    int u = -1;
    if (std::fscanf(f, "%d", &u) != 1) u = -1;
    pclose(f);
    return u;
}

int g_only_cold = -1, g_only_mode = -1;   // --cold 0|1, --mode block|parts: one configuration only

void bench(const Dev& d, const std::vector<DevWeights>& sets, int reps, int pairs, const std::vector<int>& widths) {
    constexpr int kN = 48;
    std::printf("\nbench: us per read, %d consecutive reads in a graph, each value the median of %d replays; old and new "
                "alternated, %d pairs, the median of each; cold = the reads cycle through %d weight sets (inject on, parts "
                "c_k %d); util = the GPU's utilization before each pair (min..max %%)\n", kN, reps, pairs, kColdSets, CKP);
    std::printf("   T  mode   weights    old    new   new-old  ratio   util\n");
    for (int T : widths)
        for (Mode mode : {Mode::None, Mode::Block, Mode::Parts})
            for (int cold = 0; cold < 2; ++cold) {
                if ((g_only_cold >= 0 && cold != g_only_cold) || (g_only_mode >= 0 && (int) mode != g_only_mode)) continue;
                TimedGraph g[2];
                for (int path : {kOld, kNew})
                    g[path - 1] = capture(g_st, kN, [&] {
                        for (int i = 0; i < kN; ++i)
                            read_path(args(d, sets[cold ? i % kColdSets : 0], T, mode, true, mode == Mode::None), path, g_st);
                    });
                std::vector<double> v[2];
                int umin = 1000, umax = -1;
                for (int p = 0; p < pairs; ++p) {
                    const int u = gpu_utilization();
                    umin = std::min(umin, u), umax = std::max(umax, u);
                    for (int k = 0; k < 2; ++k) v[k].push_back(time_graph(g[k], g_st, reps));
                }
                const double o = median(v[0]), n = median(v[1]);
                std::printf("  %2d  %-5s  %-7s  %5.2f  %5.2f  %+7.2f  %5.3f  %d..%d\n", T, mode_name(mode), cold ? "cold" : "hot",
                            o, n, n - o, n / o, umin, umax);
                for (auto& x : g) CK(cudaGraphExecDestroy(x.exec));
            }
}

// ---- data -----------------------------------------------------------------------------------------------------------

HostInputs random_inputs(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const auto fill = [&](std::vector<float>& v, size_t count, float sd, float mean = 0) {
        v.resize(count);
        for (auto& x : v) x = mean + sd * nd(rng);
    };
    HostInputs in;
    fill(in.R, (size_t) TM * D, 1.f);
    fill(in.bo, (size_t) TM * H, .5f);
    fill(in.parts, (size_t) TM * CKP * H, .5f);
    fill(in.cw, (size_t) TM * CKP, .3f, .1f);
    fill(in.shared, (size_t) TM * H, .3f);
    fill(in.inj, (size_t) TM * S4, 1.f);
    fill(in.wn, D, .1f, 1.f);
    in.winj.resize((size_t) S4 * D);
    for (auto& x : in.winj) x = bf16_bits(.02f * nd(rng));
    return in;
}

// the random inputs with, token by token: zero rows, a spike among tiny values, saturated gates, an infinite block
// output, tiny (subnormal-range) rows, all-equal rows
HostInputs adversarial_inputs(std::mt19937& rng) {
    HostInputs in = random_inputs(rng);
    for (int t = 0; t < TM; ++t) {
        float* R = in.R.data() + (size_t) t * D;
        switch (t % 7) {
        case 0:   // a zero stream row, and its block output zero
            std::fill(R + (t % 4) * H, R + (t % 4 + 1) * H, 0.f);
            std::fill(in.bo.begin() + (size_t) t * H, in.bo.begin() + (size_t) (t + 1) * H, 0.f);
            break;
        case 1:   // one spike among tiny values in every stream: most E4M3 codes flush to zero
            for (int i = 0; i < D; ++i) R[i] = 1e-6f * R[i];
            for (int s = 0; s < S4; ++s) R[s * H + (t * 37 + s * 11) % H] = 3e4f;
            break;
        case 2:   // saturated gates (2 sigmoid(inj / 4) -> 0 or 2)
            for (int s = 0; s < S4; ++s) in.inj[t * S4 + s] = s % 2 ? 400.f : -400.f;
            break;
        case 3:   // an infinite block output and weight: R' infinite, the token's rows NaN downstream
            in.bo[(size_t) t * H + 5] = INFINITY;
            in.parts[((size_t) t * CKP + 1) * H + 7] = -INFINITY;
            break;
        case 4:   // tiny rows: the norms near epsilon
            for (int i = 0; i < D; ++i) R[i] *= 1e-20f;
            break;
        case 5:   // all-equal rows: ties in every maximum
            for (int i = 0; i < D; ++i) R[i] = (i / H) % 2 ? .75f : -.75f;
            break;
        default: break;
        }
    }
    return in;
}

int main_(int argc, char** argv) {
    bool do_bench = false, bench_only = false;
    int reps = 21, pairs = 7;
    std::vector<int> bench_widths = {1, 2, 4, 8, 16, 32};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--bench") do_bench = true;
        else if (a == "--bench-only") do_bench = bench_only = true;
        else if (a == "--reps" && i + 1 < argc) reps = std::max(1, std::atoi(argv[++i]));
        else if (a == "--pairs" && i + 1 < argc) pairs = std::max(1, std::atoi(argv[++i]));
        else if (a == "--cold" && i + 1 < argc) g_only_cold = std::atoi(argv[++i]);
        else if (a == "--mode" && i + 1 < argc) g_only_mode = std::string(argv[++i]) == "parts" ? 2 : std::string(argv[i]) == "none" ? 0 : 1;
        else if (a == "--widths" && i + 1 < argc) {
            bench_widths.clear();
            for (const char* q = argv[++i]; *q;) {
                char* e = nullptr;
                bench_widths.push_back((int) std::strtol(q, &e, 10));
                q = *e == ',' ? e + 1 : e;
            }
        }
    }
    int n = 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0 || cudaGetDeviceProperties(&prop, 0) != cudaSuccess ||
        !basalt::core::cuda_cc_is_ours(prop.major, prop.minor)) {
        std::printf("hc_fp8_mix_short_parity: no sm_89 device\n");
        return 77;
    }
    CK(cudaStreamCreateWithFlags(&g_st, cudaStreamNonBlocking));
    std::mt19937 rng(11);
    Dev d{};
    CK(cudaMalloc(&d.R, (size_t) TM * D * 4));
    CK(cudaMalloc(&d.Rw, (size_t) TM * D * 4));
    CK(cudaMalloc(&d.bo, (size_t) TM * H * 4));
    CK(cudaMalloc(&d.parts, (size_t) TM * CKP * H * 4));
    CK(cudaMalloc(&d.cw, (size_t) TM * CKP * 4));
    CK(cudaMalloc(&d.shared, (size_t) TM * H * 4));
    CK(cudaMalloc(&d.inj, (size_t) TM * S4 * 4));
    CK(cudaMalloc(&d.wn, (size_t) D * 4));
    CK(cudaMalloc(&d.winj, (size_t) S4 * D * 2));
    CK(cudaMalloc(&d.Rout, (size_t) TM * D * 4));
    CK(cudaMalloc(&d.mixed, (size_t) TM * H * 4));
    CK(cudaMalloc(&d.injout, (size_t) TM * S4 * 4));
    // weight sets: [0] ordinary, [1] adversarial (large codes and scales: silu saturates, the rank vector spans E4M3)
    std::vector<DevWeights> sets;
    const int nsets = do_bench ? kColdSets : 2;
    for (int i = 0; i < nsets; ++i) {
        HostWeights w;
        random_weights(rng, LR, D, i == 1 ? 2e-2f : 1e-4f, w, true);
        random_weights(rng, D, LR, i == 1 ? 1.f : 1e-3f, w, false);
        DevWeights s{upload(w.dc), upload(w.uc), upload(w.ds), upload(w.us)};
        hc_fp8_mix_register(s.dc, s.dc, s.ds);
        hc_fp8_mix_register(s.uc, s.uc, s.us);
        sets.push_back(s);
    }

    int fails = 0;
    if (bench_only) {
        bench(d, sets, reps, pairs, bench_widths);
        return 0;
    }
    if (!transposed_mma_probe()) ++fails;
    const std::vector<int> widths = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20, 24, 31, 32, 33,
                                     40, 47, 48, 49, 63, 64};
    const HostInputs data[2] = {random_inputs(rng), adversarial_inputs(rng)};
    const char* const data_name[2] = {"random", "adversarial"};
    for (int di = 0; di < 2; ++di) {
        upload_inputs(data[di], d);
        for (int wi = 0; wi < 2; ++wi)
            for (Mode mode : {Mode::None, Mode::Block, Mode::Parts})
                for (bool inject : {false, true}) {
                    Diff total;
                    size_t nonfinite = 0;
                    for (int T : widths)
                        for (bool in_place : {false, true}) {
                            const Out a = run(d, sets[wi], T, mode, inject, in_place, kOld, 0xff);
                            const Out b = run(d, sets[wi], T, mode, inject, in_place, kNew, 0x7f);
                            const Diff x = compare(a, b, T, inject, in_place, 0xff, 0x7f);
                            for (size_t i = 0; i < (size_t) T * H; ++i) nonfinite += !std::isfinite(b.mixed[i]);
                            total.r += x.r, total.mixed += x.mixed, total.inject += x.inject, total.past += x.past;
                            if (x.total() != 0) {
                                ++fails;
                                std::printf("FAIL %s data, weights %d, mode %s inject %d T %d %s: R %zu mixed %zu inject %zu "
                                            "past the window %zu\n", data_name[di], wi, mode_name(mode), inject, T,
                                            in_place ? "in place" : "out of place", x.r, x.mixed, x.inject, x.past);
                            }
                        }
                    std::printf("%-11s weights %d mode %-5s inject %d: short vs four kernels, T 1..64 (%zu widths) out of "
                                "place and in place, values that differ in bits: R_out %zu mixed %zu inject %zu, past the "
                                "window %zu (non-finite mixed values compared: %zu)\n",
                                data_name[di], wi, mode_name(mode), inject, widths.size(), total.r, total.mixed,
                                total.inject, total.past, nonfinite);
                }
    }
    upload_inputs(data[0], d);

    // the dispatch: the short read to kShortColumns tokens, the encoded route past it; BASALT_HC_READ=old: the encoded
    // route for every window
    for (int old_env = 0; old_env < 2; ++old_env) {
        if (old_env) setenv("BASALT_HC_READ", "old", 1);
        size_t diffs = 0;
        for (int T : {1, 2, 7, 8, 9, 16, 64, 65, 80})
            for (Mode mode : {Mode::Block, Mode::Parts}) {
                const Out a = run(d, sets[0], T, mode, true, false, kDispatch, 0xff);
                const Out b = run(d, sets[0], T, mode, true, false, !old_env && T <= hi::kShortColumns ? kNew : kOld, 0x7f);
                const Diff x = compare(a, b, T, true, false, 0xff, 0x7f);
                diffs += x.total();
                if (x.total() != 0) {
                    ++fails;
                    std::printf("FAIL dispatch%s T %d mode %s: %zu values differ\n", old_env ? " (BASALT_HC_READ=old)" : "", T,
                                mode_name(mode), x.total());
                }
            }
        unsetenv("BASALT_HC_READ");
        std::printf("dispatch%s vs the route it takes (short to %d tokens), T 1..80: values that differ %zu\n",
                    old_env ? " with BASALT_HC_READ=old" : "", old_env ? 0 : hi::kShortColumns, diffs);
    }

    // 128 in-place reads in a row: one at a time and graph replays, each route; every result the same bits
    for (int T : {1, 2, 4, 8, 16, 33, 64}) {
        const Out ref = chain(d, sets[0], T, kOld, 128, false);
        const Out old_graph = chain(d, sets[0], T, kOld, 128, true);
        const Out eager = chain(d, sets[0], T, kNew, 128, false);
        const Out graph = chain(d, sets[0], T, kNew, 128, true, 3);
        size_t k[3];
        k[0] = compare(ref, old_graph, T, true, true, 0x5a, 0x5a).total();
        k[1] = compare(ref, eager, T, true, true, 0x5a, 0x5a).total();
        k[2] = compare(ref, graph, T, true, true, 0x5a, 0x5a).total();
        std::printf("chain T %2d: 128 in-place reads, values that differ from the four kernels one at a time: four kernels "
                    "in a graph %zu, short one at a time %zu, short graph (3rd replay) %zu\n", T, k[0], k[1], k[2]);
        if (k[0] + k[1] + k[2] != 0) {
            ++fails;
            std::printf("FAIL chain T %d\n", T);
        }
    }

    // the short read beside a kernel that holds most SMs (its CTAs, the reductions' last ones included, run a few at a
    // time on the rest)
    {
        const int sms = prop.multiProcessorCount;
        CK(cudaFuncSetAttribute(hog_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        cudaStream_t hog;
        CK(cudaStreamCreateWithFlags(&hog, cudaStreamNonBlocking));
        size_t diffs = 0;
        int overlapped = 0;   // hog runs the reads finished inside (they ran beside it, not after it)
        cudaEvent_t hog_start, hog_end, reads_end;
        CK(cudaEventCreate(&hog_start));
        CK(cudaEventCreate(&hog_end));
        CK(cudaEventCreate(&reads_end));
        for (int T : {1, 8, 16, 33, 64}) {
            const Out a = run(d, sets[0], T, Mode::Parts, true, false, kOld, 0xff);
            poison(d, 0x7f, T);
            // about 50 ms at 2.5 GHz on all SMs but 6
            CK(cudaEventRecord(hog_start, hog));
            hog_kernel<<<sms - 6, 32, 99 * 1024, hog>>>(125'000'000LL);
            CK(cudaGetLastError());
            CK(cudaEventRecord(hog_end, hog));
            for (int i = 0; i < 4; ++i) read_path(args(d, sets[0], T, Mode::Parts, true, false), kNew, g_st);
            CK(cudaEventRecord(reads_end, g_st));
            sync_or_die(g_st, "short read beside a kernel holding most SMs");
            sync_or_die(hog, "hog");
            float reads = 0, whole = 0;
            CK(cudaEventElapsedTime(&reads, hog_start, reads_end));
            CK(cudaEventElapsedTime(&whole, hog_start, hog_end));
            overlapped += reads < whole;
            const Out b = fetch(d, false, T);
            const Diff x = compare(a, b, T, true, false, 0xff, 0x7f);
            diffs += x.total();
            if (x.total() != 0) {
                ++fails;
                std::printf("FAIL short read beside the hog T %d: %zu values differ\n", T, x.total());
            }
        }
        CK(cudaStreamDestroy(hog));
        std::printf("short read beside a kernel holding %d SMs (the reads finished inside it %d of 5 times), T 1, 8, 16, "
                    "33, 64: values that differ from the four kernels %zu\n", sms - 6, overlapped, diffs);
    }

    std::printf("hc_fp8_mix_short_parity: %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    if (do_bench) bench(d, sets, reps, pairs, bench_widths);
    return fails ? 1 : 0;
}

}  // namespace basalt::kernels::hcs_test

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    return basalt::kernels::hcs_test::main_(argc, argv);
}
#endif
