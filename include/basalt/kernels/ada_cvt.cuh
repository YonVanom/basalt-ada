// include/basalt/kernels/ada_cvt.cuh - the narrow-float conversions sm_89 (Ada) has no instruction for, in software.
// Device code only (no kernel): include from a .cu. Used behind BASALT_ADA_DEVICE (include/basalt/core/cuda_cc.hpp) by
// fp4_cvt.cuh and narrow_bf16.cuh; tests/kernels/ada/ada_cvt_test.cu checks every input against a host table.
//
//  - E2M1 (FP4) codes to f16: sm_89 has cvt.rn.f16x2.e4m3x2 but not the e2m1x2 form (sm_100a / sm_120a and later).
//    Every E2M1 value (+-{0, 0.5, 1, 1.5, 2, 3, 4, 6}) is exact in f16, and its low f16 byte is zero, so the high
//    byte of each magnitude comes from one byte-permute table lookup (prmt), and the sign is bit 3 of the code moved to
//    bit 7 of that byte. Code 8 (negative zero) gives -0.0, as the instruction does.
//  - bf16x2 multiply: mul.rn.bf16x2 needs sm_90; fma.rn.bf16x2 (sm_80) with a -0.0 addend rounds the same exact product
//    once, and x * y + (-0) is x * y for every x * y, signed zeros included.
#pragma once

#include <cstdint>

namespace basalt::kernels::ada {

/// the f16 high bytes of the E2M1 magnitudes 0..7 (0, 0.5, 1, 1.5, 2, 3, 4, 6), as two words for prmt
constexpr uint32_t kE2m1F16HiLo = 0x3E3C3800u;   // magnitudes 0..3
constexpr uint32_t kE2m1F16HiHi = 0x46444240u;   // magnitudes 4..7

/// the four bytes of w, each two E2M1 codes (the low nibble the lower half), as four f16x2 words: d[j] holds byte j's
/// two codes, the low nibble in the lower half - the layout of cvt.rn.f16x2.e2m1x2 applied to each byte
__device__ __forceinline__ void e2m1x8_f16x2(uint32_t w, uint32_t (&d)[4]) {
    // prmt selectors: the 3-bit magnitudes of the four low nibbles (byte j's in selector nibble j), then the high ones
    const uint32_t ml = w & 0x07070707u;
    const uint32_t mh = (w >> 4) & 0x07070707u;
    const uint32_t ul = ml | (ml >> 4);   // byte 0 = m0 | m1 << 4, byte 2 = m2 | m3 << 4
    const uint32_t uh = mh | (mh >> 4);
    const uint32_t sl = (ul & 0xFFu) | ((ul >> 8) & 0xFF00u);
    const uint32_t sh = (uh & 0xFFu) | ((uh >> 8) & 0xFF00u);
    // the f16 high byte of each code, the sign (code bit 3) in its bit 7
    const uint32_t hl = __byte_perm(kE2m1F16HiLo, kE2m1F16HiHi, sl) | ((w & 0x08080808u) << 4);
    const uint32_t hh = __byte_perm(kE2m1F16HiLo, kE2m1F16HiHi, sh) | (w & 0x80808080u);
    // byte j of hl to bits 8..15 (the lower f16), byte j of hh to bits 24..31 (the upper f16); the low bytes are zero.
    // prmt selector nibble 4 picks byte 0 of the second operand, which is zero; result byte 1 takes byte j.
    d[0] = __byte_perm(hl, 0u, 0x4404u) | (__byte_perm(hh, 0u, 0x4404u) << 16);
    d[1] = __byte_perm(hl, 0u, 0x4414u) | (__byte_perm(hh, 0u, 0x4414u) << 16);
    d[2] = __byte_perm(hl, 0u, 0x4424u) | (__byte_perm(hh, 0u, 0x4424u) << 16);
    d[3] = __byte_perm(hl, 0u, 0x4434u) | (__byte_perm(hh, 0u, 0x4434u) << 16);
}

/// a * b on bf16x2, rounded once (mul.rn.bf16x2 semantics) with the sm_80 fma
__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
    return d;
}

}  // namespace basalt::kernels::ada
