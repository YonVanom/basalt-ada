// tests/kernels/gdn_seg_split_parity.cpp - dec_gdn_gates, then dec_gdn_rec_seg_split (split kernel per segment, then
// the norm), against dec_gdn_rec_seg (a cluster per head) bitwise: h, gates, betas, the raw qkv channels, y, y16 and the q8_1 rows, over
// segment mixes up to the batch window's 16 rows, with and without SegDst, both widths and both output gates, the
// norm in place (a.o == a.y), and tree segments (a parent per row).  dec_gdn_rec_seg is itself bitwise to dec_gdn_rec per segment (dec_gdn_parity).
// Exit 77 without a GPU.
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/core/cuda_cc.hpp"
#if BASALT_ADA   // the sm_89 reference: the per-stage verify kernels (no clusters) and a CPU reference
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <algorithm>
#include <cmath>
#endif

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::kernels;

namespace {

std::mt19937 rng(7);
std::normal_distribution<float> nd(0.f, 1.f);
cudaStream_t S0;
int fails = 0;

template <class T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
std::vector<float> randn(size_t n, float sd) {
    std::vector<float> v(n);
    for (auto& x : v) x = sd * nd(rng);
    return v;
}
std::vector<uint16_t> randbf(size_t n, float sd) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) {
        const float f = sd * nd(rng);
        uint32_t u;
        std::memcpy(&u, &f, 4);
        x = (uint16_t) (u >> 16);
    }
    return v;
}
void* zeros(size_t bytes) {
    void* d = nullptr;
    cudaMalloc(&d, bytes);
    cudaMemset(d, 0xff, bytes);   // unwritten bytes compare too
    return d;
}
bool same(const char* what, const void* a, const void* b, size_t bytes) {
    std::vector<unsigned char> x(bytes), y(bytes);
    cudaStreamSynchronize(S0);
    cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(y.data(), b, bytes, cudaMemcpyDeviceToHost);
    size_t d = 0;
    for (size_t i = 0; i < bytes; ++i) d += x[i] != y[i];
    if (d) std::printf("  %s: %zu bytes differ\n", what, d);
    return d == 0;
}

struct Geo {
    int n_embd, h_k, h_v;
};

#if BASALT_ADA
// Ada port: dec_gdn_rec_seg is itself the sm_89 block-per-head body there, so the split path is also checked against
// references that share no code with it.  Per segment: the gates against gdn_ab_multi and the raw qkv channels against
// the input, bitwise; a chain of up to kVerifySegMaxT rows against gdn_conv_l2_multi + gdn_step_norm_multi +
// native_quantize_q8_1 (the verify window's per-stage kernels), bitwise in h, y, y16 and the q8_1 rows; a longer chain
// or a tree against a double-precision CPU reference (each tree node along its path), h and y within 1e-4 / 1e-3.
template <class T> std::vector<T> dn(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
uint16_t bf16_rn(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
double rel_err(const float* a, const double* b, size_t n) {
    double m = 0;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs((double) a[i] - b[i]) / (1.0 + std::fabs(b[i])));
    return m;
}
// rows `path` (window row indices, in order) through the conv from the state's history, the q/k L2 norm, the
// recurrence from the state and the gated norm; h and y of the path's last row
void cpu_path(const Geo& g, const std::vector<float>& st, const std::vector<float>& qkv, const std::vector<float>& z,
              const std::vector<float>& cw, const std::vector<float>& gam, const std::vector<float>& ga,
              const std::vector<float>& be, const std::vector<int>& path, GdnGate act, std::vector<double>& h_out,
              std::vector<double>& y_out) {
    const int SS = 128, C = 2 * g.h_k * SS + g.h_v * SS, VD = g.h_v * SS, qk = SS * g.h_k;
    const float* hist = st.data() + (size_t) SS * g.h_v * SS;
    std::vector<double> sd(st.begin(), st.begin() + (size_t) SS * g.h_v * SS), h((size_t) C), oc(SS);
    for (size_t i = 0; i < path.size(); ++i) {
        for (int c = 0; c < C; ++c) {
            double win[4];
            for (int j = 0; j < 4; ++j) {
                const int src = (int) i - 3 + j;   // path position of tap j
                win[j] = src >= 0 ? qkv[(size_t) path[(size_t) src] * C + c] : hist[(size_t) c * 3 + (size_t) (src + 3)];
            }
            double sum = 0;
            for (int j = 0; j < 4; ++j) sum += win[j] * cw[(size_t) c * 4 + j];
            h[(size_t) c] = sum / (1.0 + std::exp(-sum));
        }
        for (int hd = 0; hd < 2 * g.h_k; ++hd) {
            double ss = 0;
            for (int k = 0; k < SS; ++k) ss += h[(size_t) hd * SS + k] * h[(size_t) hd * SS + k];
            for (int k = 0; k < SS; ++k) h[(size_t) hd * SS + k] /= std::sqrt(ss + 1e-6);
        }
        const int t = path[i];
        y_out.assign((size_t) VD, 0.0);
        for (int hd = 0; hd < g.h_v; ++hd) {
            const int qh = hd % g.h_k;
            const double gg = std::exp((double) ga[(size_t) t * g.h_v + hd]), b = be[(size_t) t * g.h_v + hd];
            for (int j = 0; j < SS; ++j) {
                double kv = 0;
                for (int k = 0; k < SS; ++k) kv += sd[((size_t) k * g.h_v + hd) * SS + j] * h[(size_t) (qk + qh * SS + k)];
                const double delta = (h[(size_t) (2 * qk + hd * SS + j)] - gg * kv) * b;
                double o = 0;
                for (int k = 0; k < SS; ++k) {
                    double& v = sd[((size_t) k * g.h_v + hd) * SS + j];
                    v = gg * v + h[(size_t) (qk + qh * SS + k)] * delta;
                    o += v * h[(size_t) (qh * SS + k)];
                }
                oc[(size_t) j] = o / std::sqrt((double) SS);
            }
            double ss = 0;
            for (int j = 0; j < SS; ++j) ss += oc[(size_t) j] * oc[(size_t) j];
            const double sc = 1.0 / std::sqrt(ss / SS + 1e-6);
            for (int j = 0; j < SS; ++j) {
                const double zz = z[(size_t) t * VD + hd * SS + j], sg = 1.0 / (1.0 + std::exp(-zz));
                y_out[(size_t) hd * SS + j] = oc[(size_t) j] * sc * gam[(size_t) j] * (act == GdnGate::Silu ? zz * sg : sg);
            }
        }
    }
    h_out = h;
}
// the split path's outputs of `seg` against the references above; out_* are its buffers, row r of segment k at
// dst_row[k] + r (h, gate, beta, qkv) or at the window row (y, y16, yq)
bool ada_reference(const Geo& g, const std::vector<int>& seg, const std::vector<float*>& states,
                   const std::vector<int32_t*>& parents, const DecRecArgs& a, const std::vector<size_t>& dst_row,
                   const float* out_h, const float* out_gate, const float* out_beta, const float* out_qkv, const float* out_y,
                   const uint16_t* out_y16, const void* out_yq) {
    const int SS = 128, C = 2 * g.h_k * SS + g.h_v * SS, VD = g.h_v * SS, E = g.n_embd;
    int rows = 0;
    for (int n : seg) rows += n;
    const size_t sf = (size_t) SS * g.h_v * SS + (size_t) C * 3, qrow = (size_t) (VD / 32) * 36;
    const bool silu = a.gate_act == GdnGate::Silu;
    float *h_r, *g_r, *b_r, *y_r;
    void* yq_r;
    cudaMalloc(&h_r, (size_t) rows * C * 4); cudaMalloc(&g_r, (size_t) rows * g.h_v * 4); cudaMalloc(&b_r, (size_t) rows * g.h_v * 4);
    cudaMalloc(&y_r, (size_t) rows * VD * 4); cudaMalloc(&yq_r, (size_t) rows * qrow);
    const std::vector<float> qkv = dn(a.qkv, (size_t) rows * C), z = dn(a.z, (size_t) rows * VD), cw = dn(a.conv_w, (size_t) C * 4),
                             gam = dn(a.gamma, SS);
    bool ok = true;
    double eh = 0, ey = 0;
    int n_bit = 0, n_cpu = 0;
    for (size_t k = 0, r0 = 0; k < seg.size(); r0 += seg[k++]) {
        const int n = seg[k];
        float* st = states[k];
        gdn_ab_multi(a.x + r0 * E, a.w_alpha, a.w_beta, a.dt, a.ssm_a, g_r + r0 * g.h_v, b_r + r0 * g.h_v, E, g.h_v, n, S0);
        const bool chain = parents.empty();
        if (chain) gdn_conv_l2_multi(st + (size_t) SS * g.h_v * SS, a.qkv + r0 * C, a.conv_w, h_r + r0 * C, C, 2 * g.h_k, a.eps, n, S0, 0);
        const bool bitwise = chain && n <= kVerifySegMaxT;
        if (bitwise) {
            gdn_step_norm_multi(st, h_r + r0 * C, C, g_r + r0 * g.h_v, b_r + r0 * g.h_v, a.z + r0 * VD, a.gamma, a.eps, y_r + r0 * VD,
                                g.h_k, g.h_v, n, nullptr, S0, 0, silu);
            native_quantize_q8_1(y_r + r0 * VD, (char*) yq_r + r0 * qrow, VD, n, S0);
        }
        cudaStreamSynchronize(S0);
        const size_t d0 = dst_row[k];
        ok = same("ref gate", g_r + r0 * g.h_v, out_gate + d0 * g.h_v, (size_t) n * g.h_v * 4) && ok;
        ok = same("ref beta", b_r + r0 * g.h_v, out_beta + d0 * g.h_v, (size_t) n * g.h_v * 4) && ok;
        if (out_qkv) ok = same("ref qkv", a.qkv + r0 * C, out_qkv + d0 * C, (size_t) n * C * 4) && ok;
        if (chain) ok = same("ref h", h_r + r0 * C, out_h + d0 * C, (size_t) n * C * 4) && ok;
        if (bitwise) {
            ++n_bit;
            ok = same("ref y", y_r + r0 * VD, out_y + r0 * VD, (size_t) n * VD * 4) && ok;
            ok = same("ref yq", (char*) yq_r + r0 * qrow, (const char*) out_yq + r0 * qrow, (size_t) n * qrow) && ok;
            const std::vector<float> yr = dn(y_r + r0 * VD, (size_t) n * VD);
            const std::vector<uint16_t> y16 = dn(out_y16 + r0 * VD, (size_t) n * VD);
            size_t d = 0;
            for (size_t i = 0; i < yr.size(); ++i) d += y16[i] != bf16_rn(yr[i]);
            if (d) std::printf("  ref y16: %zu values differ\n", d);
            ok = ok && d == 0;
            continue;
        }
        // the CPU reference, each row along its path (a chain's path is its rows so far)
        ++n_cpu;
        const std::vector<float> s0 = dn(st, sf), ga = dn(out_gate + d0 * g.h_v, (size_t) n * g.h_v),
                                 be = dn(out_beta + d0 * g.h_v, (size_t) n * g.h_v), hg = dn(out_h + d0 * C, (size_t) n * C),
                                 yg = dn(out_y + r0 * VD, (size_t) n * VD);
        std::vector<int32_t> par((size_t) n, -1);
        if (!chain) par = dn(parents[k], (size_t) n);
        const std::vector<float> qs(qkv.begin() + (long) (r0 * C), qkv.begin() + (long) ((r0 + n) * C)),
                                 zs(z.begin() + (long) (r0 * VD), z.begin() + (long) ((r0 + n) * VD));
        for (int t = 0; t < n; ++t) {
            std::vector<int> path;
            if (chain) for (int u = 0; u <= t; ++u) path.push_back(u);
            else {
                for (int u = t; u >= 0; u = par[(size_t) u]) path.push_back(u);
                std::reverse(path.begin(), path.end());
            }
            std::vector<double> hc, yc;
            cpu_path(g, s0, qs, zs, cw, gam, ga, be, path, a.gate_act, hc, yc);
            eh = std::max(eh, rel_err(hg.data() + (size_t) t * C, hc.data(), (size_t) C));
            ey = std::max(ey, rel_err(yg.data() + (size_t) t * VD, yc.data(), (size_t) VD));
        }
    }
    const bool cpu_ok = eh < 1e-4 && ey < 1e-3;
    std::printf("  sm_89 reference: %d segment(s) bitwise vs the per-stage kernels, %d vs CPU (max rel err h %.2g y %.2g)%s\n",
                n_bit, n_cpu, eh, ey, ok && cpu_ok ? "" : " FAIL");
    for (void* p : {(void*) h_r, (void*) g_r, (void*) b_r, (void*) y_r, yq_r}) cudaFree(p);
    return ok && cpu_ok;
}
#endif

void run(const Geo& g, const std::vector<int>& seg, bool use_dst, GdnGate gate, bool in_place, bool tree = false) {
    const int SS = 128, C = 2 * g.h_k * SS + g.h_v * SS, VD = g.h_v * SS, E = g.n_embd;
    int rows = 0, max_n = 0;
    for (int n : seg) { rows += n; max_n = std::max(max_n, n); }
    const size_t sf = (size_t) SS * g.h_v * SS + (size_t) C * 3;
    std::vector<float*> states;
    std::vector<int32_t*> parents;
    std::vector<SegRow> first;
    for (size_t k = 0, r0 = 0; k < seg.size(); r0 += seg[k++]) {
        states.push_back(up(randn(sf, 0.05f)));
        int32_t* par = nullptr;
        if (tree) {   // node i's parent: one of the nodes before it
            std::vector<int32_t> p(seg[k]);
            for (int i = 0; i < seg[k]; ++i) p[i] = i == 0 ? -1 : (int32_t) (rng() % i);
            parents.push_back(par = up(p));
        }
        first.push_back(SegRow{states.back(), (int32_t) r0, 0, seg[k], seg[k], (int32_t) k, 0, par});
    }
    SegRow* d_rows = up(first);
    DecRecArgs a;
    a.qkv = up(randn((size_t) rows * C, 1.f));
    a.conv_w = up(randn((size_t) C * 4, 0.5f));
    a.x = up(randn((size_t) rows * E, 1.f));
    const std::vector<uint16_t> wa = randbf((size_t) g.h_v * E, 0.02f), wb = randbf((size_t) g.h_v * E, 0.02f);
    a.w_alpha = up(wa);
    a.w_beta = up(wb);
    a.dt = up(randn(g.h_v, 0.5f));
    a.ssm_a = up(randn(g.h_v, 0.5f));
    a.z = up(randn((size_t) rows * VD, 1.f));
    a.gamma = up(randn(SS, 1.f));
    a.C = C; a.n_embd = E; a.h_k = g.h_k; a.h_v = g.h_v; a.eps = 1e-6f; a.gate_act = gate;
    // one set of outputs per path
    struct Out {
        float *h, *gate, *beta, *y, *o, *qkv;
        uint16_t* y16;
        void* yq;
    } o[2];
    const size_t yq_bytes = (size_t) rows * (VD / 32) * 36;
    for (Out& x : o) {
        x.h = (float*) zeros((size_t) 2 * kDecMaxT * C * 4);
        x.gate = (float*) zeros((size_t) 2 * kDecMaxT * g.h_v * 4);
        x.beta = (float*) zeros((size_t) 2 * kDecMaxT * g.h_v * 4);
        x.qkv = (float*) zeros((size_t) 2 * kDecMaxT * C * 4);
        x.y = (float*) zeros((size_t) rows * VD * 4);
        x.o = in_place ? x.y : (float*) zeros((size_t) rows * VD * 4);
        x.y16 = (uint16_t*) zeros((size_t) rows * VD * 2);
        x.yq = zeros(yq_bytes);
    }
    // with SegDst, segment k's rows go to its own stretch (row 2 k kDecMaxT / seg size .. ) of each buffer
    std::vector<SegDst> dh[2];
    SegDst* dd[2] = {nullptr, nullptr};
    float* gates = (float*) zeros((size_t) 2 * rows * g.h_v * 4);
    for (int p = 0; p < 2; ++p) {
        if (!use_dst) continue;
        for (size_t k = 0; k < seg.size(); ++k) {
            const size_t r = k * (2 * kDecMaxT / seg.size());
            dh[p].push_back(SegDst{o[p].qkv + r * C, o[p].h + r * C, o[p].gate + r * g.h_v, o[p].beta + r * g.h_v});
        }
        dd[p] = up(dh[p]);
    }
    for (int p = 0; p < 2; ++p) {
        DecRecArgs b = a;
        b.h = o[p].h; b.gate = o[p].gate; b.beta = o[p].beta; b.y = o[p].y; b.y16 = o[p].y16; b.yq = o[p].yq;
        if (p == 0) dec_gdn_rec_seg(b, d_rows, 0, (int) seg.size(), max_n, S0, dd[0]);
        else {
            b.o = o[p].o;
            dec_gdn_gates(b, rows, gates, S0);
            dec_gdn_rec_seg_split(b, d_rows, 0, (int) seg.size(), max_n, rows, S0, dd[1], 0, 0, gates);
        }
    }
    bool ok = cudaStreamSynchronize(S0) == cudaSuccess;
    for (int p = 1; p < 2; ++p) {
    ok = same("h", o[0].h, o[p].h, (size_t) 2 * kDecMaxT * C * 4) && ok;
    ok = same("gate", o[0].gate, o[p].gate, (size_t) 2 * kDecMaxT * g.h_v * 4) && ok;
    ok = same("beta", o[0].beta, o[p].beta, (size_t) 2 * kDecMaxT * g.h_v * 4) && ok;
    ok = same("qkv", o[0].qkv, o[p].qkv, (size_t) 2 * kDecMaxT * C * 4) && ok;
    ok = same("y", o[0].y, o[p].y, (size_t) rows * VD * 4) && ok;
    ok = same("y16", o[0].y16, o[p].y16, (size_t) rows * VD * 2) && ok;
    ok = same("yq", o[0].yq, o[p].yq, yq_bytes) && ok;
    }
#if BASALT_ADA
    {
        std::vector<size_t> dst_row;
        for (size_t k = 0, r0 = 0; k < seg.size(); r0 += seg[k++]) dst_row.push_back(use_dst ? k * (2 * kDecMaxT / seg.size()) : r0);
        DecRecArgs b = a;
        ok = ada_reference(g, seg, states, parents, b, dst_row, o[1].h, o[1].gate, o[1].beta, use_dst ? o[1].qkv : nullptr, o[1].y,
                           o[1].y16, o[1].yq) && ok;
    }
#endif
    std::printf("n_embd %d segments", E);
    for (int n : seg) std::printf(" %d", n);
    std::printf("%s%s%s%s: %s\n", use_dst ? ", dst" : "", gate == GdnGate::Silu ? ", silu" : "", in_place ? ", in place" : "",
                tree ? ", tree" : "", ok ? "bitwise" : "FAIL");
    if (!ok) ++fails;
    for (float* p : states) cudaFree(p);
    for (int32_t* p : parents) cudaFree(p);
    for (const void* p : {(const void*) d_rows, (const void*) a.qkv, (const void*) a.conv_w, (const void*) a.x, (const void*) a.w_alpha,
                          (const void*) a.w_beta, (const void*) a.dt, (const void*) a.ssm_a, (const void*) a.z, (const void*) a.gamma,
                          (const void*) dd[0], (const void*) dd[1], (const void*) gates})
        cudaFree(const_cast<void*>(p));
    for (Out& x : o) {
        for (void* p : {(void*) x.h, (void*) x.gate, (void*) x.beta, (void*) x.qkv, (void*) x.y, (void*) x.y16, x.yq}) cudaFree(p);
        if (!in_place) cudaFree(x.o);
    }
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) return 77;
    cudaStreamCreate(&S0);
    const Geo big{5120, 16, 48}, small{2560, 16, 32};
    const std::vector<std::vector<int>> mixes = {{1, 1}, {5, 3}, {8, 8}, {2, 14}, {16}, {4, 4, 4}, {9, 7}};
    for (const Geo& g : {big, small})
        for (const auto& m : mixes) run(g, m, false, GdnGate::Sigmoid, false);
    for (const auto& m : mixes) run(big, m, true, GdnGate::Silu, true);
    run(small, {6, 3}, true, GdnGate::Sigmoid, true);
    for (const auto& m : mixes) run(big, m, true, GdnGate::Silu, true, true);
    run(small, {8, 5, 3}, false, GdnGate::Sigmoid, false, true);
#if BASALT_ADA   // the Qwen4-35B-A3B geometry (hidden 2048, 32 value heads)
    const Geo a3b{2048, 16, 32};
    for (const auto& m : mixes) run(a3b, m, false, GdnGate::Sigmoid, false);
    for (const auto& m : mixes) run(a3b, m, true, GdnGate::Silu, true);
    for (const auto& m : mixes) run(a3b, m, true, GdnGate::Sigmoid, true, true);
#endif
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
