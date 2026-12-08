// src/models/qwen4exp/kernels/qsa_prompt_union_ada.inc - included by qsa_prompt_union.cu in an Ada (sm_89) build only,
// inside its anonymous namespace. Ada port, workstream WS-ATTN (docs/ada-port/STATUS-attn.md).
//
// split_ada_kernel: split_d_kernel<true, GATE, BF> (INT8 KV) restructured for the RTX 4090, bit for bit its results.
//
// Why: split_d moves 1 MiB of int8 K and V a (query, KV head) from the L2, 32 GiB for a 16k-query chunk, and on the
// 4090 it reaches only ~2.2 TB/s of the ~4.7 TB/s the L2 delivers to such gathers: each sequence-warp pair has one
// 4 KiB load in flight at a time (K, then V, then the next K), and the pair syncs three times a stage around the
// shared FP16 tile. Without its loads the kernel takes 8.4 ms a chunk, without its arithmetic 15.6 ms: it is the load
// pipeline. Here:
//   * the codes are never decoded into a shared FP16 tile: each MMA fragment is read as bytes from the staged codes and
//     decoded in registers with the very same FP16 operations (code ^ 0x80 into a half's mantissa, minus 1152, times
//     the row's per-64 scale), so a fragment holds the values ldmatrix read from split_d's tile;
//   * each warp stages only what it reads (its 16 keys' half rows of K and V, and their scales), so the stage loop has
//     no barrier but the pair's one exchange of partial logits a stage, and every warp keeps its own K and V loads in
//     flight: the next stage's K is issued as soon as QK is done with this one's, the next V as soon as PV is;
//   * the shared memory a warp holds is 4 KiB of codes (16 keys x 128 bytes, K and V), not 12 KiB of tiles.
// Unchanged, so the bits are: the warps' roles (four sequence warps of 16 keys a 64-key stage, two D warps a half of
// the head dimension each), every MMA with its operands in the same fragment layout and order, the sum of the two D
// halves' logits, the masking, the online softmax and its log2 scaling, the end-of-row merge of the four sequence
// states, the gate and the int8 row image (the epilogue below is split_d's own text).
//
// The codes of a warp's half row sit in shared memory as 16-byte chunks XOR-swizzled by the row (chunk c of row r at
// position c ^ (r & 7)), which keeps both fragment reads free of bank conflicts.

struct SplitAdaWarp {
    alignas(16) uint8_t k[16 * 128];   // 16 keys' half rows of K codes (this warp's 128 dimensions)
    alignas(16) uint8_t v[16 * 128];
    alignas(16) uint16_t ks[16 * 2];   // the half rows' two per-64 scales
    alignas(16) uint16_t vs[16 * 2];
};
struct SplitAdaSmem {
    union {
        struct {
            SplitAdaWarp w[8];
            float xch[8][32 * 4];   // the partial logits a D warp hands its partner
        } p;
        alignas(16) uint16_t queries[UHEADS * 256];
        struct {
            alignas(16) float out[4 * UHEADS * 256];
            float mxs[4 * UHEADS], sums[4 * UHEADS];
        } fin;
    };
    int rows[4 * 513];   // the query's cells' rows (the selection's widest is 4 * 513 cells)
    float red[8];        // the int8 rows' block amax
    int last;            // this CTA is its row's last
};
// two CTAs an SM (100 KiB of shared memory an SM, 1 KiB of it reserved per CTA). The kernel has no static shared
// memory: a static variable puts the dynamic block at an offset that is not a multiple of 128 bytes, which on the 4090
// halves the cp.async fill rate of the 128-byte half rows (measured: 7.7 -> 15.6 ms a 16k chunk of loads alone).
static_assert(sizeof(SplitAdaSmem) + 64 <= 50176, "split-D (Ada) shared memory past two CTAs an SM");

__device__ __forceinline__ unsigned ld_u16(unsigned addr) {
    unsigned short v;
    asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(v) : "r"(addr));
    return v;
}
__device__ __forceinline__ unsigned ld_u8(unsigned addr) {
    unsigned short v;
    asm volatile("ld.shared.u8 %0, [%1];\n" : "=h"(v) : "r"(addr));
    return v;
}
__device__ __forceinline__ unsigned ld_u32(unsigned addr) {
    unsigned v;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr));
    return v;
}
// cp.async with a source size: 0 bytes read (a key past the selection) fills the 16 or 4 bytes with zeros, as
// split_d's explicit zero stores do, without a branch
__device__ __forceinline__ void cp16z(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(saddr(dst)), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp4z(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(saddr(dst)), "l"(src), "r"(valid ? 4 : 0));
}
__device__ __forceinline__ void cp_wait1() { asm volatile("cp.async.wait_group 1;\n" ::); }
// two int8 codes (low byte the first) times their FP16 scales: split_d's expand, two values at a time
__device__ __forceinline__ unsigned dec2(unsigned two, __half2 sc2) {
    const unsigned word = two ^ 0x8080u;
    const unsigned b = __byte_perm(word, 0x64646464u, 0x4140);
    const unsigned bias = 0x64806480u;
    const __half2 codes = __hsub2(*reinterpret_cast<const __half2*>(&b), *reinterpret_cast<const __half2*>(&bias));
    const __half2 v = __hmul2(codes, sc2);
    return *reinterpret_cast<const unsigned*>(&v);
}

template <bool GATE, bool BF>
__global__ void __launch_bounds__(256, 2)
    split_ada_kernel(const void* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                     const int32_t* __restrict__ steps, int cap, const UnionTile* __restrict__ tiles, int n_q,
                     int n_kv_heads, int page_size, float* __restrict__ attn, const void* __restrict__ qfull,
                     uint16_t* __restrict__ o16, RowQ rq) {
    using S = SplitAdaSmem;
    constexpr int N = 64;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    S& s = *reinterpret_cast<S*>(smem_raw);
    const int qi = (int) blockIdx.x / n_kv_heads, head = (int) blockIdx.x % n_kv_heads;   // the KV heads of a query side by side
    if (tiles[qi / UQ].count != UFALLBACK) return;
    const int end = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    if (end <= 0) return;
    const int32_t* my = ids + (size_t) qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int seq = warp >> 1, slice = warp & 1;
    const int n_head = n_kv_heads * UHEADS;

    // every row the query reads, once: the cells, then the page table (dependent loads), for all its keys at the start
    // instead of a stage ahead, where a loaded L2's latency held up the next stage's loads
    for (int i = t; i < end; i += 256) {
        const int cell = __ldg(my + i);
        s.rows[i] = (__ldg(p.page_table + cell / page_size) * n_kv_heads + head) * page_size + (cell % page_size);
    }
    // the queries as split_d stages them, then this warp's B fragments
    for (int i = t; i < UHEADS * 32; i += 256) {
        const int h = i / 32, d = (i % 32) * 8;
        const size_t at = ((size_t) qi * n_head + head * UHEADS + h) * 256 + d;
        if constexpr (BF) {
            const uint4 r = __ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(q) + at));
            *reinterpret_cast<uint4*>(s.queries + h * 256 + swz(h, d)) =
                make_uint4(pack_h2(bf_lo(r.x), bf_hi(r.x)), pack_h2(bf_lo(r.y), bf_hi(r.y)),
                           pack_h2(bf_lo(r.z), bf_hi(r.z)), pack_h2(bf_lo(r.w), bf_hi(r.w)));
        } else {
            const float4* src = reinterpret_cast<const float4*>(static_cast<const float*>(q) + at);
            const float4 x = __ldg(src), y = __ldg(src + 1);
            *reinterpret_cast<uint4*>(s.queries + h * 256 + swz(h, d)) =
                make_uint4(pack_h2(x.x, x.y), pack_h2(x.z, x.w), pack_h2(y.x, y.y), pack_h2(y.z, y.w));
        }
    }
    __syncthreads();
    unsigned qf[8][2];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int r = lane & 7, d = (slice * 8 + k) * 16 + ((lane >> 3) & 1) * 8;
        ldsm_x2(qf[k][0], qf[k][1], saddr(s.queries + r * 256 + swz(r, d)));
    }
    __syncthreads();   // the queries' bytes become the warps' stages

    const auto pair_sync = [&]() {
        switch (seq) {
            case 0: asm volatile("bar.sync 1, 64;\n" ::: "memory"); break;
            case 1: asm volatile("bar.sync 2, 64;\n" ::: "memory"); break;
            case 2: asm volatile("bar.sync 3, 64;\n" ::: "memory"); break;
            default: asm volatile("bar.sync 4, 64;\n" ::: "memory"); break;
        }
    };
    const int first_key = seq * 16;
    // the row of key lane % 16 of the stage at `start` (-1 past the selection)
    const auto row_of = [&](int start) {
        const int key = start + first_key + (lane & 15);
        return key < end ? s.rows[key] : -1;
    };
    SplitAdaWarp& wm = s.p.w[warp];
    const unsigned kbase = saddr(wm.k), vbase = saddr(wm.v), ksb = saddr(wm.ks), vsb = saddr(wm.vs);
    // this warp's half rows of the 16 keys (lane L: key L % 16's row), K or V, codes and scales
    const auto stage = [&](bool key, int rows) {
        const int8_t* codes = key ? p.k_q : p.v_q;
        const uint16_t* sc = key ? p.k_scale : p.v_scale;
        uint8_t* base = key ? wm.k : wm.v;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = j * 4 + (lane >> 3), c = lane & 7;
            const int r = __shfl_sync(0xffffffffu, rows, k);
            cp16z(base + k * 128 + ((c ^ (k & 7)) * 16), codes + (size_t) max(r, 0) * 256 + slice * 128 + c * 16, r >= 0);
        }
        if (lane < 16)
            cp4z((key ? wm.ks : wm.vs) + lane * 2, sc + (size_t) max(rows, 0) * 4 + slice * 2, rows >= 0);
    };

    float acc[8][4];
#pragma unroll
    for (int n = 0; n < 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float mx[2] = {-INFINITY, -INFINITY}, smx[2] = {0.0f, 0.0f}, sum[2] = {0.0f, 0.0f};
    constexpr float scale = 1.4426950408889634f / 16.0f;

    const int rows = row_of(0);
    stage(true, rows);
    cp_commit();
    stage(false, rows);
    cp_commit();
    for (int start = 0; start < end; start += N) {
        const bool more = start + N < end;
        const int next = more ? row_of(start + N) : -1;
        cp_wait1();   // K arrived (V may still be in flight)
        __syncwarp();
        float score[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        {
            // the K scales of rows gid and gid + 8: this half's two 64-dim groups
            const unsigned s0 = ld_u32(ksb + gid * 4), s1 = ld_u32(ksb + (gid + 8) * 4);
            const __half2 sc[2][2] = {
                {__halves2half2(__ushort_as_half((unsigned short) (s0 & 0xffffu)),
                                __ushort_as_half((unsigned short) (s0 & 0xffffu))),
                 __halves2half2(__ushort_as_half((unsigned short) (s0 >> 16)),
                                __ushort_as_half((unsigned short) (s0 >> 16)))},
                {__halves2half2(__ushort_as_half((unsigned short) (s1 & 0xffffu)),
                                __ushort_as_half((unsigned short) (s1 & 0xffffu))),
                 __halves2half2(__ushort_as_half((unsigned short) (s1 >> 16)),
                                __ushort_as_half((unsigned short) (s1 >> 16)))}};
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                // A fragment of keys 0..15 x dims 16 k .. 16 k + 15 of this half: (row gid, 2 lid), (gid + 8, 2 lid),
                // (gid, 2 lid + 8), (gid + 8, 2 lid + 8), two dims each
                const unsigned r0 = kbase + gid * 128 + ((k ^ gid) * 16) + lid * 2;
                const unsigned r1 = kbase + (gid + 8) * 128 + ((k ^ gid) * 16) + lid * 2;
                unsigned kf[4];
                kf[0] = dec2(ld_u16(r0), sc[0][k / 4]);
                kf[1] = dec2(ld_u16(r1), sc[1][k / 4]);
                kf[2] = dec2(ld_u16(r0 + 8), sc[0][k / 4]);
                kf[3] = dec2(ld_u16(r1 + 8), sc[1][k / 4]);
                mma(score, kf, qf[k][0], qf[k][1]);
            }
        }
        __syncwarp();   // every lane is done with the K codes
        if (more) stage(true, next);
        cp_commit();
        // the partial logits to the partner (the first sync: the partner has read the last stage's)
        pair_sync();
        *reinterpret_cast<float4*>(&s.p.xch[warp][lane * 4]) = make_float4(score[0], score[1], score[2], score[3]);
        pair_sync();
        {
            const float4 x = *reinterpret_cast<const float4*>(&s.p.xch[warp ^ 1][lane * 4]);
            // addition is commutative: both D warps hold the same logits (split_d's own sum)
            score[0] += x.x; score[1] += x.y; score[2] += x.z; score[3] += x.w;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (start + first_key + gid + (j / 2) * 8 >= end) score[j] = -INFINITY;
        float m[2] = {fmaxf(score[0], score[2]), fmaxf(score[1], score[3])};
        float alpha[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], o));
            const float prev = mx[h];
            mx[h] = fmaxf(mx[h], m[h]);
            smx[h] = mx[h] == -INFINITY ? 0.0f : mx[h] * scale;
            alpha[h] = ex2(__fmaf_rn(prev, scale, -smx[h]));
        }
        unsigned pf[2];
        float ts[2] = {0.0f, 0.0f};
        {
            float pr[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                pr[j] = ex2(__fmaf_rn(score[j], scale, -smx[j % 2]));
                ts[j % 2] += pr[j];
            }
            const unsigned packed[2] = {pack_h2(pr[0], pr[1]), pack_h2(pr[2], pr[3])};
            const int src = lid * 8 + gid / 2;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const unsigned lo = __shfl_sync(0xffffffffu, packed[j], src);
                const unsigned hi = __shfl_sync(0xffffffffu, packed[j], src + 4);
                pf[j] = __byte_perm(lo, hi, (gid & 1) ? 0x7632 : 0x5410);
            }
        }
        sum[0] = __fmaf_rn(sum[0], alpha[0], ts[0]);
        sum[1] = __fmaf_rn(sum[1], alpha[1], ts[1]);
        cp_wait1();   // V arrived (the next K may still be in flight)
        __syncwarp();
        {
            // V's scales: keys 2 lid, 2 lid + 1, 2 lid + 8, 2 lid + 9, both groups
            const unsigned w0 = ld_u32(vsb + (lid * 2) * 4), w1 = ld_u32(vsb + (lid * 2 + 1) * 4);
            const unsigned w2 = ld_u32(vsb + (lid * 2 + 8) * 4), w3 = ld_u32(vsb + (lid * 2 + 9) * 4);
            // sc[pair][group]: (key 2 lid (+ 8), key 2 lid + 1 (+ 8)) of a group
            unsigned scw[2][2] = {{__byte_perm(w0, w1, 0x5410), __byte_perm(w0, w1, 0x7632)},
                                  {__byte_perm(w2, w3, 0x5410), __byte_perm(w2, w3, 0x7632)}};
            // the rows of keys 2 lid, 2 lid + 1, 2 lid + 8, 2 lid + 9
            const int ra = lid * 2, rb = lid * 2 + 1, rc = lid * 2 + 8, rd = lid * 2 + 9;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[n][j] *= alpha[j % 2];
                // A fragment of V^T: dims 16 n + gid (+ 8) x keys (2 lid, 2 lid + 1) (+ 8), the bytes of two rows
                const unsigned ca = vbase + ra * 128 + ((n ^ (ra & 7)) * 16) + gid;
                const unsigned cb = vbase + rb * 128 + ((n ^ (rb & 7)) * 16) + gid;
                const unsigned cc = vbase + rc * 128 + ((n ^ (rc & 7)) * 16) + gid;
                const unsigned cd = vbase + rd * 128 + ((n ^ (rd & 7)) * 16) + gid;
                const __half2 s01 = *reinterpret_cast<const __half2*>(&scw[0][n / 4]);
                const __half2 s89 = *reinterpret_cast<const __half2*>(&scw[1][n / 4]);
                unsigned vf[4];
                vf[0] = dec2(ld_u8(ca) | (ld_u8(cb) << 8), s01);
                vf[1] = dec2(ld_u8(ca + 8) | (ld_u8(cb + 8) << 8), s01);
                vf[2] = dec2(ld_u8(cc) | (ld_u8(cd) << 8), s89);
                vf[3] = dec2(ld_u8(cc + 8) | (ld_u8(cd + 8) << 8), s89);
                mma(acc[n], vf, pf[0], pf[1]);
            }
        }
        __syncwarp();   // every lane is done with the V codes
        if (more) stage(false, next);
        cp_commit();
    }
    cp_wait0();
    __syncthreads();
    // ---- from here split_d_kernel's text: the four sequence states merged, the gate, the int8 rows ----
    // the sequence warps' states: unnormalized rows [seq][head][256], the log2 maximum and the sum per head
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float l = sum[h];
#pragma unroll
        for (int o = 4; o <= 16; o <<= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
        if (gid == 0 && slice == 0) {
            s.fin.mxs[seq * UHEADS + lid * 2 + h] = l > 0.0f ? smx[h] : -INFINITY;
            s.fin.sums[seq * UHEADS + lid * 2 + h] = l;
        }
    }
#pragma unroll
    for (int n = 0; n < 8; ++n)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            s.fin.out[(seq * UHEADS + lid * 2 + j % 2) * 256 + (slice * 8 + n) * 16 + gid + (j / 2) * 8] = acc[n][j];
    __syncthreads();
    float pmax = 0.0f;   // this thread's largest |stored value| (as FP16)
    {
        const int h = warp;
        float M = -INFINITY;
#pragma unroll
        for (int w = 0; w < 4; ++w) M = fmaxf(M, s.fin.mxs[w * UHEADS + h]);
        float wt[4], denom = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float mw = s.fin.mxs[w * UHEADS + h];
            wt[w] = mw == -INFINITY ? 0.0f : ex2(mw - M);
            denom = __fmaf_rn(wt[w], s.fin.sums[w * UHEADS + h], denom);
        }
        const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float a = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) a = __fmaf_rn(wt[w], s.fin.out[(w * UHEADS + h) * 256 + lane * 8 + i], a);
            v[i] = a * inv;
        }
        const int hh = head * UHEADS + h;
        const size_t at = ((size_t) qi * n_head + hh) * 256 + lane * 8;
        if constexpr (GATE) {
            const size_t gat = ((size_t) qi * n_head + hh) * 512 + 256 + lane * 8;
            float gg[8];
            if constexpr (BF) {
                const uint4 r = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(qfull) + gat);
                const unsigned w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) { gg[2 * i] = bf_lo(w[i]); gg[2 * i + 1] = bf_hi(w[i]); }
            } else {
                const float4* g = reinterpret_cast<const float4*>(static_cast<const float*>(qfull) + gat);
                const float4 g0 = g[0], g1 = g[1];
                const float t8[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) gg[i] = t8[i];
            }
            unsigned short r16[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const __half g = __float2half_rn(v[i] * (1.0f / (1.0f + expf(-gg[i]))));
                pmax = fmaxf(pmax, fabsf(__half2float(g)));
                r16[i] = __half_as_ushort(g);
            }
            *reinterpret_cast<uint4*>(o16 + at) = *reinterpret_cast<const uint4*>(r16);
        } else {
            float4* dst = reinterpret_cast<float4*>(attn + at);
            dst[0] = make_float4(v[0], v[1], v[2], v[3]);
            dst[1] = make_float4(v[4], v[5], v[6], v[7]);
        }
    }
    if constexpr (GATE) {
        if (rq.codes == nullptr) return;
        pmax = basalt::prefill::i8::block_amax<256>(pmax, s.red);
        if (t == 0) rq.pamax[(size_t) qi * n_kv_heads + head] = pmax;
        // rowq_last with the flag in the dynamic block
        __threadfence();
        __syncthreads();
        if (t == 0) s.last = atomicAdd(rq.count + qi, 1) == n_kv_heads - 1;
        __syncthreads();
        if (!s.last) return;
        __threadfence();
        rowq_emit(rq, o16, qi, n_kv_heads, t, 256);
    }
}

template <bool GATE, bool BF>
bool split_ada_ready() {
    static std::atomic<bool> attr[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(split_ada_kernel<GATE, BF>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) sizeof(SplitAdaSmem)) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    return true;
}

// BASALT_QSA_ADA_ATTN=old: the kernels as ported (split_d), for comparison; read at each call
inline bool ada_attn_old() {
    const char* e = std::getenv("BASALT_QSA_ADA_ATTN");
    return e != nullptr && e[0] == 'o';
}

// split_d's launch with the Ada kernel for INT8 KV (FP16 KV keeps split_d)
template <bool Q8, bool GATE, bool BF>
bool launch_split_ada(const void* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                      const UnionTile* tiles, int64_t n_q, const QsaShapes& s, float* attn, const void* qf,
                      uint16_t* o16, RowQ rq, cudaStream_t st) {
    if (!Q8 || ada_attn_old())
        return launch_split_d<Q8, GATE, BF>(q, pools, ids, steps, cap, tiles, n_q, s, attn, qf, o16, rq, st);
    if (!split_ada_ready<GATE, BF>()) return false;
    split_ada_kernel<GATE, BF><<<dim3((unsigned) (n_q * s.n_head_kv)), 256, (int) sizeof(SplitAdaSmem), st>>>(
        q, pools, ids, steps, (int) cap, tiles, (int) n_q, (int) s.n_head_kv, (int) s.page_size, attn, qf, o16, rq);
    return true;
}
