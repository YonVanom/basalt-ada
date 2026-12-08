// tests/kernels/ada/hc_window_read_parity.cpp - Ada (sm_89) WS-HCB: the A3B decode's hyper-connection reads of a window
// as one hc_fp8_mix_read of the window's width (fused_gr.cu a3b_read_multi) against the per-token reads it replaces
// (BASALT_HC_WINDOW=token: one one-token read a token, in order), bit for bit, through the engine's entry point
// fused_gr_read_multi with the active shape Qwen4-35B-A3B and FP8 matrices registered as the pack's loader does:
//   - the engine's argument layouts: the verify window's two layer reads (record_layer.cpp gr_read_group: the attention
//     read with and without the pending write, the MLP read with the injection buffers swapped), the verify head's read
//     (record_head.cpp: the pending write, no injection matrix, one shared inject_out pointer), the MTP drafter's
//     attention and MLP reads (mtp/forward.cpp, T > 1) and its final mixer read (mtp/forward.cpp's Ada branch, T > 1:
//     also checked against gr_read row by row, the code it replaces); and an out-of-place variant;
//   - window widths 1..17, then 20, 24, 31, 32, 33, 48, 63, 64 and, past the 64-token window limit, 65, 96, 128, 129;
//   - random and adversarial data (zero rows, a spike among tiny values, saturated gates, an infinite block output and
//     the NaNs it makes, near-epsilon rows, all-equal rows), two weight sets (one with large codes and scales);
//   - with BASALT_HC_READ unset (the short read to 8 tokens, the encoded route past it) and =old (the encoded route);
//   - argument arrays that are not one window, which must take the per-token loop: rows in reverse order, one token
//     with other weights, a token's injection written where the next token reads its pending injection, mixed rows
//     inside a later token's R, R_out shifted by one token (each token writes the next one's R);
//   - every byte of one arena holding all the read's inputs and outputs (so also every row outside the window and
//     every byte a read must not write) compared after the two paths, both from the same random contents;
//   - the graph each path records (3 kernel nodes a window read, 3 a token on the per-token path: the window path is
//     taken where it should be and not elsewhere);
//   - a decode-like chain captured in a graph (per layer the attention read with the pending write, then the MLP read,
//     12 layers with their own weights), replayed 3 times, both paths.
// With --bench: us per verify window of n tokens (n 1..8) for one layer read (the attention read with its pending
// write, in place), per-token reads against one window read, 80 reads in a graph (the decode's reads of one window:
// 40 layers x 2), weights hot (one set) or cold (24 sets cycled, more than L2), alternated ABAB (--pairs, default 7),
// each value the median of --reps (21) replays; the medians and the GPU's utilization before each pair. Exit 77
// without sm_89.
//
//     build/hc_window_read_parity [--bench | --bench-only] [--reps N] [--pairs N] [--widths 1,2,..] [--cold 0|1]
#include "basalt/core/cuda_cc.hpp"
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/models/qwen4exp/kernels/gr.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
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
    std::printf("hc_window_read_parity: an Ada (sm_89) build only\n");
    return 77;
}
#else

namespace basalt::kernels::hcb_test {

constexpr int H = 2048, S4 = 4, D = H * S4, LR = 256;
constexpr int TM = 136;          // rows in the buffers: the widest window tested plus room
constexpr int kColdSets = 24;    // more weight bytes than L2 holds
constexpr int kChainLayers = 12;

uint16_t bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

template <class T>
T* upload(const std::vector<T>& v) {
    T* p = nullptr;
    CK(cudaMalloc(&p, v.size() * sizeof(T)));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

// one hc matrix set as the loader registers it (hc8.cpp: the FP8 codes keyed by their own address), the norm and the
// injection matrix
struct Weights {
    const uint16_t *down, *up, *inject;
    const float* norm;
};

Weights make_weights(std::mt19937& rng, bool large) {
    std::uniform_int_distribution<int> code(0, 253);
    std::uniform_real_distribution<float> sc(.5f, 1.5f);
    std::normal_distribution<float> nd(0.f, 1.f);
    const auto codes = [&](size_t n) {
        std::vector<uint8_t> c(n);
        for (auto& x : c) {
            int v = code(rng);
            if ((v & 0x7f) == 0x7f) v ^= 1;   // no NaN code
            x = (uint8_t) v;
        }
        return c;
    };
    const auto scales = [&](int rows, float s) {
        std::vector<uint16_t> v(rows);
        for (auto& x : v) x = bf16_bits(s * sc(rng));
        return v;
    };
    uint8_t* dc = upload(codes((size_t) LR * D));
    uint16_t* ds = upload(scales(LR, large ? 2e-2f : 1e-4f));
    uint8_t* uc = upload(codes((size_t) D * LR));
    uint16_t* us = upload(scales(D, large ? 1.f : 1e-3f));
    hc_fp8_mix_register(dc, dc, ds);
    hc_fp8_mix_register(uc, uc, us);
    std::vector<float> wn(D);
    for (auto& x : wn) x = 1.f + .1f * nd(rng);
    std::vector<uint16_t> wi((size_t) S4 * D);
    for (auto& x : wi) x = bf16_bits(.02f * nd(rng));
    return Weights{reinterpret_cast<const uint16_t*>(dc), reinterpret_cast<const uint16_t*>(uc), upload(wi), upload(wn)};
}

// the arena: every input and output buffer of the reads, one allocation, the same contents before both paths
struct Arena {
    // offsets in floats
    static constexpr size_t kR = 0, kR2 = kR + (size_t) TM * D, kBo = kR2 + (size_t) TM * D, kInj = kBo + (size_t) TM * H,
                            kInj2 = kInj + (size_t) TM * S4, kMixed = kInj2 + (size_t) TM * S4,
                            kHeadInj = kMixed + (size_t) TM * H, kLo = kHeadInj + 64, kRs = kLo + (size_t) TM * LR,
                            kDummy = kRs + (size_t) TM * S4, kTotal = kDummy + 64;
    float* dev = nullptr;
    std::vector<float> init;     // the contents every run starts from
    float* init_dev = nullptr;   // the same on the device
    float* at(size_t off) const { return dev + off; }
};

void fill_host(Arena& a, std::mt19937& rng, bool adversarial) {
    std::normal_distribution<float> nd(0.f, 1.f);
    a.init.resize(Arena::kTotal);
    for (auto& x : a.init) x = nd(rng);
    for (size_t i = 0; i < (size_t) TM * H; ++i) a.init[Arena::kBo + i] *= .5f;
    if (!adversarial) return;
    for (int t = 0; t < TM; ++t) {
        float* R = a.init.data() + Arena::kR + (size_t) t * D;
        float* bo = a.init.data() + Arena::kBo + (size_t) t * H;
        float* inj = a.init.data() + Arena::kInj + (size_t) t * S4;
        float* inj2 = a.init.data() + Arena::kInj2 + (size_t) t * S4;
        switch (t % 7) {
        case 0:   // a zero stream row, and its block output zero
            std::fill(R + (t % 4) * H, R + (t % 4 + 1) * H, 0.f);
            std::fill(bo, bo + H, 0.f);
            break;
        case 1:   // one spike among tiny values in every stream
            for (int i = 0; i < D; ++i) R[i] *= 1e-6f;
            for (int s = 0; s < S4; ++s) R[s * H + (t * 37 + s * 11) % H] = 3e4f;
            break;
        case 2:   // saturated gates
            for (int s = 0; s < S4; ++s) inj[s] = inj2[s] = s % 2 ? 400.f : -400.f;
            break;
        case 3:   // an infinite block output: R' infinite, the token's rows NaN downstream
            bo[5] = INFINITY;
            break;
        case 4:   // tiny rows: the norms near epsilon
            for (int i = 0; i < D; ++i) R[i] *= 1e-20f;
            break;
        case 5:   // all-equal rows
            for (int i = 0; i < D; ++i) R[i] = (i / H) % 2 ? .75f : -.75f;
            break;
        default: break;
        }
    }
}
void fill_arena(Arena& a, std::mt19937& rng, bool adversarial) {
    fill_host(a, rng, adversarial);
    if (a.init_dev == nullptr) CK(cudaMalloc(&a.init_dev, Arena::kTotal * 4));
    CK(cudaMemcpy(a.init_dev, a.init.data(), Arena::kTotal * 4, cudaMemcpyHostToDevice));
}

cudaStream_t g_st;

void reset(const Arena& a) {
    CK(cudaMemcpyAsync(a.dev, a.init_dev, Arena::kTotal * 4, cudaMemcpyDeviceToDevice, g_st));
    CK(cudaStreamSynchronize(g_st));
}

std::vector<float> fetch(const Arena& a) {
    std::vector<float> v(Arena::kTotal);
    CK(cudaStreamSynchronize(g_st));
    CK(cudaMemcpy(v.data(), a.dev, v.size() * 4, cudaMemcpyDeviceToHost));
    return v;
}

size_t bits_differ(const std::vector<float>& x, const std::vector<float>& y) {
    size_t k = 0;
    for (size_t i = 0; i < x.size(); ++i) k += std::memcmp(&x[i], &y[i], 4) != 0;
    return k;
}

// ---- the engine's layouts ----------------------------------------------------------------------------------------

enum Layout {
    kAttnPending,   // record_layer gr_read_group(0, pending = true, inj2, inj)
    kAttnFirst,     // the same without the pending write (layer 0 / after a control vector)
    kMlp,           // record_layer gr_read_group(1, true, inj, inj2)
    kHead,          // record_head: pending write, no injection matrix, one inject_out pointer
    kMtpAttn,       // mtp/forward.cpp attention read: no pending write
    kMtpMlp,        // mtp/forward.cpp MLP read
    kMtpMixer,      // mtp/forward.cpp final mixer (Ada branch): no pending write, no injection matrix
    kOutOfPlace,    // the MLP read with R_out in another buffer
    kLayouts,
    // not one window: the per-token loop must run
    kReversed = kLayouts,   // rows in reverse order
    kOtherWeights,          // token 1 with another weight set
    kInjChain,              // inject_out[t] == inj_prev[t + 1]
    kMixedInR,              // mixed rows inside token 1's R
    kShiftedOut,            // R_out[t] == R[t + 1]
    kAllLayouts,
};
const char* layout_name(int l) {
    static const char* n[] = {"verify attn (pending)", "verify attn (first)", "verify mlp", "verify head", "mtp attn",
                              "mtp mlp", "mtp mixer", "out of place", "reversed rows", "other weights", "inject chain",
                              "mixed in R", "R_out shifted"};
    return n[l];
}

std::vector<FusedGrArgs> layout_args(const Arena& A, int l, int T, const Weights& w, const Weights& w2) {
    std::vector<FusedGrArgs> fa((size_t) T);
    for (int t = 0; t < T; ++t) {
        FusedGrArgs& a = fa[t];
        const int r = l == kReversed ? T - 1 - t : t;
        a.R = A.at(Arena::kR + (size_t) r * D);
        a.R_out = const_cast<float*>(a.R);
        a.apply = true;
        a.bo_prev = A.at(Arena::kBo + (size_t) r * H);
        a.inj_prev = A.at(Arena::kInj2 + (size_t) r * S4);
        a.w_norm = w.norm; a.w_down = w.down; a.w_up = w.up; a.w_inject = w.inject;
        a.eps = 1e-6f;
        a.lo = A.at(Arena::kLo + (size_t) r * LR);
        a.rs = A.at(Arena::kRs + (size_t) r * S4);
        a.inject_out = A.at(Arena::kInj + (size_t) r * S4);
        a.mixed = A.at(Arena::kMixed + (size_t) r * H);
        switch (l) {
        case kAttnFirst: a.apply = false; break;
        case kMlp:
            a.inj_prev = A.at(Arena::kInj + (size_t) t * S4);
            a.inject_out = A.at(Arena::kInj2 + (size_t) t * S4);
            break;
        case kHead: a.w_inject = nullptr; a.inject_out = A.at(Arena::kHeadInj); break;
        case kMtpAttn: a.apply = false; a.bo_prev = nullptr; a.inj_prev = nullptr; break;
        case kMtpMlp: a.inj_prev = A.at(Arena::kInj + (size_t) t * S4); a.inject_out = A.at(Arena::kInj2 + (size_t) t * S4); break;
        case kMtpMixer:
            a.apply = false; a.bo_prev = nullptr; a.inj_prev = nullptr; a.w_inject = nullptr;
            a.inject_out = A.at(Arena::kDummy);
            break;
        case kOutOfPlace: a.R_out = A.at(Arena::kR2 + (size_t) t * D); break;
        case kOtherWeights:
            if (t == 1) { a.w_down = w2.down; a.w_up = w2.up; a.w_norm = w2.norm; a.w_inject = w2.inject; }
            break;
        case kInjChain: a.inject_out = A.at(Arena::kInj2 + (size_t) (t + 1) * S4); break;
        case kMixedInR: a.mixed = A.at(Arena::kR + (size_t) D + (size_t) t * H); break;
        case kShiftedOut: a.R_out = A.at(Arena::kR + (size_t) (t + 1) * D); break;
        default: break;
        }
    }
    return fa;
}

// BASALT_HC_WINDOW=token: the per-token reads
void set_window(bool on) {
    if (on) unsetenv("BASALT_HC_WINDOW");
    else setenv("BASALT_HC_WINDOW", "token", 1);
}

void read_multi(std::vector<FusedGrArgs>& fa, float* xn) { fused_gr_read_multi(fa.data(), (int) fa.size(), xn, g_st); }

// nodes of the graph that `body` records
size_t graph_nodes(const std::function<void()>& body) {
    cudaGraph_t g;
    CK(cudaStreamBeginCapture(g_st, cudaStreamCaptureModeRelaxed));
    body();
    CK(cudaStreamEndCapture(g_st, &g));
    size_t n = 0;
    CK(cudaGraphGetNodes(g, nullptr, &n));
    CK(cudaGraphDestroy(g));
    return n;
}
// nodes of one hc_fp8_mix_read of a's rows at width T (what the window path should record for a window)
size_t read_nodes(const FusedGrArgs& a, int T) {
    HcFusedArgs h;
    h.T = T; h.n_embd = H; h.R = a.R; h.R_out = a.R_out; h.apply = a.apply; h.bo_prev = a.bo_prev;
    h.inj_prev = a.inj_prev; h.w_norm = a.w_norm; h.w_down = a.w_down; h.w_up = a.w_up; h.w_inject = a.w_inject;
    h.eps = a.eps; h.inject_out = a.inject_out; h.mixed = a.mixed;
    return graph_nodes([&] {
        if (!hc_fp8_mix_read(h, g_st)) {
            std::printf("the read was refused\n");
            std::exit(1);
        }
    });
}

// ---- timing -------------------------------------------------------------------------------------------------------

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int gpu_utilization() {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    FILE* f = popen("nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i 0 2>/dev/null", "r");
    if (f == nullptr) return -1;
    int u = -1;
    if (std::fscanf(f, "%d", &u) != 1) u = -1;
    pclose(f);
    return u;
}

cudaGraphExec_t capture(const std::function<void()>& body) {
    cudaGraph_t g;
    cudaGraphExec_t e;
    CK(cudaStreamBeginCapture(g_st, cudaStreamCaptureModeRelaxed));
    body();
    CK(cudaStreamEndCapture(g_st, &g));
    CK(cudaGraphInstantiate(&e, g, 0));
    CK(cudaGraphDestroy(g));
    for (int i = 0; i < 3; ++i) CK(cudaGraphLaunch(e, g_st));
    CK(cudaStreamSynchronize(g_st));
    return e;
}

// ms per replay, the median of `reps`
double time_graph(cudaGraphExec_t e, int reps) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    CK(cudaGraphLaunch(e, g_st));
    std::vector<double> ms;
    for (int r = 0; r < reps; ++r) {
        CK(cudaEventRecord(a, g_st));
        CK(cudaGraphLaunch(e, g_st));
        CK(cudaEventRecord(b, g_st));
        CK(cudaEventSynchronize(b));
        float x;
        CK(cudaEventElapsedTime(&x, a, b));
        ms.push_back(x);
    }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    return median(ms);
}

void bench(const Arena& A, const std::vector<Weights>& sets, float* xn, int reps, int pairs, const std::vector<int>& widths,
           int only_cold) {
    constexpr int kReads = 80;   // a verify window's layer reads: 40 layers x 2
    std::printf("\nbench: one verify window's %d layer reads (the attention read with its pending write, in place) in a "
                "graph; per token = n one-token reads a layer read (BASALT_HC_WINDOW=token), window = one read of n "
                "tokens; us per window (all %d reads) and per layer read; each value the median of %d replays, per token "
                "and window alternated, %d pairs, the median of each; cold = %d weight sets cycled; util = the GPU's "
                "utilization before each pair (min..max %%)\n", kReads, kReads, reps, pairs, kColdSets);
    std::printf("   n  weights  token/win   window/win   token/read  window/read  saved/win  ratio   util\n");
    reset(A);
    for (int n : widths)
        for (int cold = 0; cold < 2; ++cold) {
            if (only_cold >= 0 && cold != only_cold) continue;
            cudaGraphExec_t g[2];
            for (int path = 0; path < 2; ++path) {
                set_window(path == 1);
                g[path] = capture([&] {
                    for (int i = 0; i < kReads; ++i) {
                        auto fa = layout_args(A, kAttnPending, n, sets[cold ? i % kColdSets : 0], sets[0]);
                        read_multi(fa, xn);
                    }
                });
            }
            set_window(true);
            std::vector<double> v[2];
            int umin = 1000, umax = -1;
            for (int p = 0; p < pairs; ++p) {
                const int u = gpu_utilization();
                umin = std::min(umin, u), umax = std::max(umax, u);
                for (int k = 0; k < 2; ++k) v[k].push_back(time_graph(g[k], reps) * 1e3);
            }
            const double o = median(v[0]), w = median(v[1]);
            std::printf("  %2d  %-7s  %9.1f  %11.1f  %11.2f  %11.2f  %9.1f  %5.3f  %d..%d\n", n, cold ? "cold" : "hot", o, w,
                        o / kReads, w / kReads, o - w, w / o, umin, umax);
            for (auto& x : g) CK(cudaGraphExecDestroy(x));
        }
}

int main_(int argc, char** argv) {
    bool do_bench = false, bench_only = false;
    int reps = 21, pairs = 7, only_cold = -1;
    std::vector<int> bench_widths = {1, 2, 3, 4, 5, 6, 7, 8};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--bench") do_bench = true;
        else if (a == "--bench-only") do_bench = bench_only = true;
        else if (a == "--reps" && i + 1 < argc) reps = std::max(1, std::atoi(argv[++i]));
        else if (a == "--pairs" && i + 1 < argc) pairs = std::max(1, std::atoi(argv[++i]));
        else if (a == "--cold" && i + 1 < argc) only_cold = std::atoi(argv[++i]);
        else if (a == "--widths" && i + 1 < argc) {
            bench_widths.clear();
            for (const char* q = argv[++i]; *q;) {
                char* e = nullptr;
                bench_widths.push_back((int) std::strtol(q, &e, 10));
                q = *e == ',' ? e + 1 : e;
            }
        }
    }
    int ndev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0 || cudaGetDeviceProperties(&prop, 0) != cudaSuccess ||
        !basalt::core::cuda_cc_is_ours(prop.major, prop.minor)) {
        std::printf("hc_window_read_parity: no sm_89 device\n");
        return 77;
    }
    models::qwen4exp::active_shape_index_ref() = models::qwen4exp::kA3bShape;
    CK(cudaStreamCreateWithFlags(&g_st, cudaStreamNonBlocking));
    std::mt19937 rng(23);
    Arena A;
    CK(cudaMalloc(&A.dev, Arena::kTotal * 4));
    float* xn = nullptr;   // fused_gr_read_multi's scratch (not used by the FP8 read)
    CK(cudaMalloc(&xn, (size_t) TM * D * 4));
    std::vector<Weights> sets;
    const int nsets = do_bench ? std::max(kColdSets, kChainLayers * 2) : kChainLayers * 2;
    for (int i = 0; i < nsets; ++i) sets.push_back(make_weights(rng, i == 1));
    unsetenv("BASALT_HC_READ");

    if (bench_only) {
        fill_arena(A, rng, false);
        bench(A, sets, xn, reps, pairs, bench_widths, only_cold);
        return 0;
    }
    int fails = 0;
    const std::vector<int> widths = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20, 24, 31, 32, 33, 48,
                                     63, 64, 65, 96, 128, 129};
    Arena data[2];
    for (int di = 0; di < 2; ++di) {
        data[di].dev = A.dev;
        fill_arena(data[di], rng, di == 1);
    }
    const char* const data_name[2] = {"random", "adversarial"};

    // window path against the per-token reads, every layout, width, data, weight set and route (the encoded route of
    // BASALT_HC_READ=old at fewer widths)
    const std::vector<int> old_widths = {1, 2, 3, 4, 7, 8, 9, 16, 33, 64, 65, 129};
    for (int old_route = 0; old_route < 2; ++old_route) {
        if (old_route) setenv("BASALT_HC_READ", "old", 1);
        for (int l = 0; l < kAllLayouts; ++l) {
            size_t diff = 0, nonfinite = 0, runs = 0;
            for (int di = 0; di < 2; ++di)
                for (int wi = 0; wi < 2; ++wi)
                    for (int T : old_route ? old_widths : widths) {
                        if (l >= kLayouts && T < 2) continue;
                        if ((l == kInjChain || l == kShiftedOut) && T + 1 > TM) continue;
                        std::vector<FusedGrArgs> fa = layout_args(data[di], l, T, sets[wi], sets[wi ^ 1]);
                        std::vector<float> out[2];
                        for (int path = 0; path < 2; ++path) {
                            set_window(path == 1);
                            reset(data[di]);
                            read_multi(fa, xn);
                            CK(cudaGetLastError());
                            out[path] = fetch(data[di]);
                        }
                        set_window(true);
                        const size_t k = bits_differ(out[0], out[1]);
                        for (size_t i = 0; i < (size_t) T * H; ++i)
                            nonfinite += !std::isfinite(out[1][(l == kMixedInR ? Arena::kR + D : Arena::kMixed) + i]);
                        ++runs;
                        diff += k;
                        if (k != 0) {
                            ++fails;
                            std::printf("FAIL %s%s, %s data, weights %d, T %d: %zu values differ from the per-token reads\n",
                                        layout_name(l), old_route ? " (BASALT_HC_READ=old)" : "", data_name[di], wi, T, k);
                        }
                    }
            std::printf("%-22s%s: window path vs per-token reads, %zu runs (2 data x 2 weight sets x widths 1..129), "
                        "arena values that differ in bits: %zu (non-finite mixed values compared: %zu)\n", layout_name(l),
                        old_route ? " [BASALT_HC_READ=old]" : "", runs, diff, nonfinite);
        }
        unsetenv("BASALT_HC_READ");
    }

    // the test sees a wrong window: the arguments that chain one token's outputs into another's inputs give other bits
    // as one read of the window (what the per-token loop is there for)
    for (int l : {kInjChain, kMixedInR, kShiftedOut}) {
        std::vector<FusedGrArgs> fa = layout_args(data[0], l, 4, sets[0], sets[1]);
        set_window(false);
        reset(data[0]);
        read_multi(fa, xn);
        const std::vector<float> ref = fetch(data[0]);
        reset(data[0]);
        HcFusedArgs h;
        h.T = 4; h.n_embd = H; h.R = fa[0].R; h.R_out = fa[0].R_out; h.apply = fa[0].apply; h.bo_prev = fa[0].bo_prev;
        h.inj_prev = fa[0].inj_prev; h.w_norm = fa[0].w_norm; h.w_down = fa[0].w_down; h.w_up = fa[0].w_up;
        h.w_inject = fa[0].w_inject; h.eps = fa[0].eps; h.inject_out = fa[0].inject_out; h.mixed = fa[0].mixed;
        if (!hc_fp8_mix_read(h, g_st)) std::exit(1);
        const size_t k = bits_differ(ref, fetch(data[0]));
        set_window(true);
        std::printf("control %s T 4: one read of the 4 rows differs from the per-token reads in %zu values (must not be "
                    "0)\n", layout_name(l), k);
        if (k == 0) ++fails;
    }

    // the final mixer's window against gr_read row by row (what mtp/forward.cpp ran before its Ada branch)
    {
        const GrShapes gs{H, S4, LR};
        void* ws_mem = nullptr;
        CK(cudaMalloc(&ws_mem, gr_workspace_bytes(gs)));
        GrWorkspace ws;
        gr_workspace_init(gs, ws_mem, ws);
        size_t diff = 0;
        for (int di = 0; di < 2; ++di)
            for (int wi = 0; wi < 2; ++wi)
                for (int T : {2, 3, 4, 5, 6, 7, 8, 9, 16, 33}) {
                    std::vector<FusedGrArgs> fa = layout_args(data[di], kMtpMixer, T, sets[wi], sets[wi]);
                    reset(data[di]);
                    for (int t = 0; t < T; ++t)
                        gr_read(fa[t].R, fa[t].w_norm, fa[t].w_down, fa[t].w_up, nullptr, fa[t].eps, gs, ws,
                                fa[t].mixed, data[di].at(Arena::kDummy), g_st);
                    const std::vector<float> ref = fetch(data[di]);
                    reset(data[di]);
                    read_multi(fa, xn);
                    const size_t k = bits_differ(ref, fetch(data[di]));
                    diff += k;
                    if (k != 0) {
                        ++fails;
                        std::printf("FAIL mtp mixer vs gr_read rows, %s data, weights %d, T %d: %zu values differ\n",
                                    data_name[di], wi, T, k);
                    }
                }
        std::printf("mtp mixer window vs gr_read row by row, T 2..33: arena values that differ %zu\n", diff);
        CK(cudaFree(ws_mem));
    }

    // the recorded graphs: one hc_fp8_mix_read's nodes a window of up to 64 tokens (a lone last token: a one-token read)
    // where the arguments are one window; one one-token read's a token on the per-token path and for the arguments that
    // are not one window (to 64 tokens: one chunk)
    {
        size_t bad = 0;
        for (int l = 0; l < kAllLayouts; ++l)
            for (int T : {1, 2, 4, 8, 9, 33, 64, 65, 129}) {
                if (l >= kLayouts && (T < 2 || T > 64)) continue;
                std::vector<FusedGrArgs> fa = layout_args(data[0], l, T, sets[0], sets[1]);
                const size_t one = read_nodes(fa[0], 1);
                size_t want_win = 0;
                if (l < kLayouts)
                    for (int t0 = 0; t0 < T; t0 += 64) want_win += read_nodes(fa[t0], std::min(64, T - t0));
                else
                    want_win = one * (size_t) T;
                set_window(false);
                const size_t tok = graph_nodes([&] { read_multi(fa, xn); });
                set_window(true);
                const size_t win = graph_nodes([&] { read_multi(fa, xn); });
                if (tok != one * (size_t) T || win != want_win) {
                    ++bad;
                    std::printf("FAIL graph nodes %s T %d: per token %zu (want %zu), window path %zu (want %zu)\n",
                                layout_name(l), T, tok, one * (size_t) T, win, want_win);
                }
            }
        fails += (int) bad;
        std::printf("graph nodes (a one-token read: %zu, a 4-token read: %zu, a 33-token read: %zu): window reads where the "
                    "arguments are one window, per-token reads elsewhere: %s\n",
                    read_nodes(layout_args(data[0], kMlp, 1, sets[0], sets[0])[0], 1),
                    read_nodes(layout_args(data[0], kMlp, 1, sets[0], sets[0])[0], 4),
                    read_nodes(layout_args(data[0], kMlp, 1, sets[0], sets[0])[0], 33), bad ? "FAIL" : "ok");
    }

    // a decode-like chain in a graph: per layer the attention read (pending write) then the MLP read, own weights
    for (int T : {1, 2, 4, 7, 8, 16}) {
        std::vector<float> out[2];
        for (int path = 0; path < 2; ++path) {
            set_window(path == 1);
            const cudaGraphExec_t e = capture([&] {
                for (int l = 0; l < kChainLayers; ++l) {
                    auto a0 = layout_args(data[0], kAttnPending, T, sets[2 * l], sets[0]);
                    read_multi(a0, xn);
                    auto a1 = layout_args(data[0], kMlp, T, sets[2 * l + 1], sets[0]);
                    read_multi(a1, xn);
                }
            });
            for (int r = 0; r < 3; ++r) {
                reset(data[0]);
                CK(cudaGraphLaunch(e, g_st));
            }
            out[path] = fetch(data[0]);
            CK(cudaGraphExecDestroy(e));
        }
        set_window(true);
        const size_t k = bits_differ(out[0], out[1]);
        std::printf("chain T %2d: %d layers x 2 reads in a graph (3rd replay), arena values that differ %zu\n", T,
                    kChainLayers, k);
        if (k != 0) ++fails;
    }

    std::printf("hc_window_read_parity: %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    if (do_bench) {
        fill_arena(A, rng, false);
        bench(A, sets, xn, reps, pairs, bench_widths, only_cold);
    }
    return fails ? 1 : 0;
}

}  // namespace basalt::kernels::hcb_test

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    return basalt::kernels::hcb_test::main_(argc, argv);
}
#endif
