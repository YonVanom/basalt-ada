// tests/kernels/ada/gdn_window_steps_test.cpp - Ada port (WS-GDN): a T-row GDN verify window and T one-row steps give
// the same recurrent state and the same outputs, bit for bit (greedy identity with drafting on and off).
//
// For every window path an sm_89 build can take - dec_gdn_rec_split + dec_gdn_rec_norm (the solo window), dec_gdn_rec
// (rec_cta_kernel, the cluster-free single-block body) and dec_gdn_gates + dec_gdn_rec_seg_split (the batch window, a
// one-row segment writing its state in place) - and T = 1..8 (16 for the solo paths):
//   window: rows 0 .. T-1 from the state S0, outputs h, gate, beta, y and the q8_1 of y; then the commit of k rows
//           (gdn_commit_layers, or gdn_commit_layers_seg for the batch path) for k = T and a k < T;
//   steps:  T one-row windows, each followed by the commit of its row, from S0.
// Checked bitwise: every row's outputs window against steps, the state and conv history after k window rows against
// the state after k steps, and every path's outputs against the other paths'.  Geometries: Qwen4-35B-A3B (hidden 2048,
// 16 key heads, 32 value heads) and Flash-Next (2560, 16, 48).  Exit 77 without an sm_89 GPU.
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::kernels;

namespace {

#define CK(x)                                                                                    \
    do {                                                                                         \
        const cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) {                                                                 \
            std::printf("CUDA %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

constexpr int S = 128, MAXR = kDecMaxT;
constexpr float EPS = 1e-6f;

struct Geo {
    const char* name;
    int n_embd, h_k, h_v;
    int C() const { return 2 * h_k * S + h_v * S; }
    int ZV() const { return h_v * S; }
    size_t SF() const { return (size_t) S * h_v * S + (size_t) C() * 3; }   // state + conv history floats
};

std::mt19937 rng(20261208);
std::vector<float> randn(size_t n, float sd) {
    std::normal_distribution<float> nd(0.f, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return v;
}
std::vector<uint16_t> randbf(size_t n, float sd) {
    std::normal_distribution<float> nd(0.f, sd);
    std::vector<uint16_t> v(n);
    for (auto& x : v) {
        const float f = nd(rng);
        uint32_t u;
        std::memcpy(&u, &f, 4);
        x = (uint16_t) (u >> 16);
    }
    return v;
}
template <class T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    CK(cudaMalloc(&d, h.size() * sizeof(T) + 64));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <class T> T* poison(size_t n) {
    T* d = nullptr;
    CK(cudaMalloc(&d, n * sizeof(T) + 64));
    CK(cudaMemset(d, 0xff, n * sizeof(T) + 64));
    return d;
}

// A layer's constants and a window's inputs (MAXR rows).
struct Layer {
    float *state0, *qkv, *x, *z, *conv_w, *dt, *ssm_a, *gamma;
    uint16_t *wa, *wb;
};
Layer make_layer(const Geo& g) {
    Layer L{};
    L.state0 = up(randn(g.SF(), 0.1f));
    L.qkv = up(randn((size_t) MAXR * g.C(), 1.f));
    L.x = up(randn((size_t) MAXR * g.n_embd, 1.f));
    L.z = up(randn((size_t) MAXR * g.ZV(), 1.f));
    L.conv_w = up(randn((size_t) g.C() * 4, 0.5f));
    std::vector<float> sa = randn(g.h_v, 1.f);
    for (auto& v : sa) v = -std::exp(v);
    L.dt = up(randn(g.h_v, 1.f));
    L.ssm_a = up(sa);
    std::vector<float> gm = randn(S, 0.1f);
    for (auto& v : gm) v += 1.f;
    L.gamma = up(gm);
    L.wa = up(randbf((size_t) g.h_v * g.n_embd, 0.03f));
    L.wb = up(randbf((size_t) g.h_v * g.n_embd, 0.03f));
    CK(cudaDeviceSynchronize());
    return L;
}

// One path's outputs, MAXR rows.
struct Out {
    float *h, *gate, *beta, *y, *o, *gab;
    void* yq;
    size_t yq_row;
};
Out make_out(const Geo& g) {
    Out o{};
    o.h = poison<float>((size_t) MAXR * g.C());
    o.gate = poison<float>((size_t) MAXR * g.h_v);
    o.beta = poison<float>((size_t) MAXR * g.h_v);
    o.y = poison<float>((size_t) MAXR * g.ZV());
    o.o = poison<float>((size_t) MAXR * g.ZV());
    o.gab = poison<float>((size_t) 2 * MAXR * g.h_v);
    o.yq_row = (size_t) (g.ZV() / 32) * 36;
    o.yq = poison<uint8_t>((size_t) MAXR * o.yq_row);
    return o;
}
void free_out(Out& o) {
    for (void* p : {(void*) o.h, (void*) o.gate, (void*) o.beta, (void*) o.y, (void*) o.o, (void*) o.gab, o.yq}) CK(cudaFree(p));
}

enum Path { kSplit, kCta, kSegSplit };
const char* path_name(Path p) { return p == kSplit ? "split+norm" : p == kCta ? "dec_gdn_rec (block)" : "seg_split (batch)"; }

// rows [r0, r0 + T) of the inputs from `state` (not written, except a one-row batch segment's in place), into the
// same rows of `o`; then the commit of the first k of them into `state`
void window_commit(const Geo& g, const Layer& L, Out& o, float* state, Path p, int r0, int T, int k, int32_t* d_k,
                   SegRow* d_rows, cudaStream_t s) {
    const int C = g.C(), ZV = g.ZV();
    DecRecArgs a;
    a.state = state; a.qkv = L.qkv + (size_t) r0 * C; a.conv_w = L.conv_w; a.x = L.x + (size_t) r0 * g.n_embd;
    a.w_alpha = L.wa; a.w_beta = L.wb; a.dt = L.dt; a.ssm_a = L.ssm_a; a.z = L.z + (size_t) r0 * ZV; a.gamma = L.gamma;
    a.h = o.h + (size_t) r0 * C; a.gate = o.gate + (size_t) r0 * g.h_v; a.beta = o.beta + (size_t) r0 * g.h_v;
    a.y = o.y + (size_t) r0 * ZV; a.yq = (char*) o.yq + (size_t) r0 * o.yq_row;
    a.C = C; a.n_embd = g.n_embd; a.h_k = g.h_k; a.h_v = g.h_v; a.eps = EPS;
    if (p == kSplit) {
        a.o = o.o + (size_t) r0 * ZV;
        dec_gdn_rec_split(a, T, s);
        dec_gdn_rec_norm(a, T, s);
    } else if (p == kCta) {
        dec_gdn_rec(a, T, s);
    } else {
        a.o = a.y;   // as record_gdn's batch path: the norm in place
        a.single_in_place = true;
        const SegRow row{state, 0, 0, T, k, 0, 0, nullptr};
        CK(cudaMemcpyAsync(d_rows, &row, sizeof row, cudaMemcpyHostToDevice, s));
        dec_gdn_gates(a, T, o.gab, s);
        dec_gdn_rec_seg_split(a, d_rows, 0, 1, T, T, s, nullptr, 0, 0, o.gab);
    }
    CK(cudaMemcpyAsync(d_k, &k, 4, cudaMemcpyHostToDevice, s));
    if (p == kSegSplit) {
        GdnCommitSeg c;
        c.rows = d_rows; c.state_off = 0; c.state_stride = g.SF(); c.h_stride = (size_t) MAXR * C; c.gb_stride = (size_t) MAXR * g.h_v;
        c.h = a.h; c.qkv = a.qkv; c.gate = a.gate; c.beta = a.beta;
        c.C = C; c.h_k = g.h_k; c.h_v = g.h_v; c.n_layers = 1; c.n_rows = 1; c.single_in_place = 1;
        gdn_commit_layers_seg(c, s, 32);
    } else {
        GdnCommitLayers c;
        c.state = state; c.h = a.h; c.qkv = a.qkv; c.gate = a.gate; c.beta = a.beta;
        c.state_stride = g.SF(); c.h_stride = (size_t) MAXR * C; c.gb_stride = (size_t) MAXR * g.h_v;
        c.C = C; c.h_k = g.h_k; c.h_v = g.h_v; c.n_layers = 1; c.n_keep = d_k;
        gdn_commit_layers(c, s, 32, T > 8 ? kDecMaxT : 8);
    }
    CK(cudaStreamSynchronize(s));   // d_k / d_rows are rewritten by the next call
}

long long diff(const char* what, const void* a, const void* b, size_t bytes) {
    std::vector<uint8_t> x(bytes), y(bytes);
    CK(cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(y.data(), b, bytes, cudaMemcpyDeviceToHost));
    long long d = 0;
    for (size_t i = 0; i < bytes; ++i) d += x[i] != y[i];
    if (d) std::printf("    %s: %lld bytes differ\n", what, d);
    return d;
}
long long diff_rows(const Geo& g, const Out& a, const Out& b, int T, const char* tag) {
    char w[64];
    long long d = 0;
    std::snprintf(w, sizeof w, "%s h", tag); d += diff(w, a.h, b.h, (size_t) T * g.C() * 4);
    std::snprintf(w, sizeof w, "%s gate", tag); d += diff(w, a.gate, b.gate, (size_t) T * g.h_v * 4);
    std::snprintf(w, sizeof w, "%s beta", tag); d += diff(w, a.beta, b.beta, (size_t) T * g.h_v * 4);
    std::snprintf(w, sizeof w, "%s y", tag); d += diff(w, a.y, b.y, (size_t) T * g.ZV() * 4);
    std::snprintf(w, sizeof w, "%s yq", tag); d += diff(w, a.yq, b.yq, (size_t) T * a.yq_row);
    return d;
}

int run_geo(const Geo& g, cudaStream_t s) {
    int fails = 0;
    const Layer L = make_layer(g);
    float *sw = poison<float>(g.SF()), *ss = poison<float>(g.SF()), *snap = poison<float>(g.SF());
    int32_t* d_k = poison<int32_t>(1);
    SegRow* d_rows = poison<SegRow>(1);
    Out ref[3] = {make_out(g), make_out(g), make_out(g)};   // each path's window outputs at the widest T, for the cross check
    for (Path p : {kSplit, kCta, kSegSplit}) {
        const int tmax = p == kSegSplit ? kVerifySegMaxT : kDecMaxT;
        for (int T = 1; T <= tmax; T = T < 8 ? T + 1 : 2 * T) {
            const int k_less = T > 1 ? (int) (rng() % (unsigned) T) : -1;   // a one-row window is always kept
            for (int k : {T, k_less}) {
                if (k < 0) continue;
                Out ow = make_out(g), os = make_out(g);
                // the window, then the commit of k rows
                CK(cudaMemcpy(sw, L.state0, g.SF() * 4, cudaMemcpyDeviceToDevice));
                window_commit(g, L, ow, sw, p, 0, T, k, d_k, d_rows, s);
                // T steps of one row, each committed; the state after k of them kept
                CK(cudaMemcpy(ss, L.state0, g.SF() * 4, cudaMemcpyDeviceToDevice));
                if (k == 0) CK(cudaMemcpy(snap, ss, g.SF() * 4, cudaMemcpyDeviceToDevice));
                for (int t = 0; t < T; ++t) {
                    window_commit(g, L, os, ss, p, t, 1, 1, d_k, d_rows, s);
                    if (t + 1 == k) CK(cudaMemcpy(snap, ss, g.SF() * 4, cudaMemcpyDeviceToDevice));
                }
                const long long dr = diff_rows(g, ow, os, T, "rows");
                const long long dst = diff("state", sw, snap, g.SF() * 4);
                // the outputs were written (the buffers start as NaN) and a commit moved the state
                bool written = true;
                {
                    std::vector<float> hy((size_t) T * g.ZV()), hh((size_t) T * g.C()), st(g.SF()), s0(g.SF());
                    CK(cudaMemcpy(hy.data(), ow.y, hy.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(hh.data(), ow.h, hh.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(st.data(), sw, st.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(s0.data(), L.state0, s0.size() * 4, cudaMemcpyDeviceToHost));
                    for (float v : hy) written = written && std::isfinite(v);
                    for (float v : hh) written = written && std::isfinite(v);
                    const bool moved = std::memcmp(st.data(), s0.data(), st.size() * 4) != 0;
                    if (moved != (k > 0)) written = false;
                }
                std::printf("%s %-20s T=%2d keep %2d: window vs %d steps: outputs %s, state %s%s\n", g.name, path_name(p), T,
                            k, T, dr ? "DIFF" : "bitwise", dst ? "DIFF" : "bitwise", written ? "" : " (OUTPUTS NOT WRITTEN)");
                fails += (dr != 0) + (dst != 0) + !written;
                if (k == T && T == kVerifySegMaxT) std::swap(ref[p], ow);
                free_out(ow); free_out(os);
            }
        }
    }
    // the three paths' outputs of the same 8-row window
    const long long d1 = diff_rows(g, ref[kSplit], ref[kCta], kVerifySegMaxT, "split vs block");
    const long long d2 = diff_rows(g, ref[kSplit], ref[kSegSplit], kVerifySegMaxT, "split vs seg_split");
    std::printf("%s paths at T=%d: split+norm vs dec_gdn_rec %s, vs seg_split %s\n", g.name, kVerifySegMaxT,
                d1 ? "DIFF" : "bitwise", d2 ? "DIFF" : "bitwise");
    fails += (d1 != 0) + (d2 != 0);
    for (Out& o : ref) free_out(o);
    for (void* p : {(void*) sw, (void*) ss, (void*) snap, (void*) d_k, (void*) d_rows, (void*) L.state0, (void*) L.qkv, (void*) L.x,
                    (void*) L.z, (void*) L.conv_w, (void*) L.dt, (void*) L.ssm_a, (void*) L.gamma, (void*) L.wa, (void*) L.wb})
        CK(cudaFree(p));
    return fails;
}

}  // namespace

int main() {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess || p.major != 8 || p.minor != 9) {
        std::printf("gdn_window_steps_test: needs an sm_89 GPU\n");
        return 77;
    }
    cudaStream_t s;
    // a blocking stream: the test's plain cudaMemcpy / cudaMemset run on the legacy default stream, and only a blocking
    // stream is ordered with it (with a non-blocking one the poison fills and state copies raced the kernels)
    CK(cudaStreamCreate(&s));
    int fails = 0;
    for (const Geo& g : {Geo{"A3B  ", 2048, 16, 32}, Geo{"Flash", 2560, 16, 48}}) fails += run_geo(g, s);
    std::printf("gdn_window_steps_test: %s\n", fails ? "FAIL" : "PASS (window rows and steps bitwise)");
    return fails ? 1 : 0;
}
