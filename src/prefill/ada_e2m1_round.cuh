#pragma once
// src/prefill/ada_e2m1_round.cuh - Ada port (sm_89): FP32 -> E2M1 rounding in software, for the FP4 quantizers of
// moe_fp4.cu and fp4_dense.cu. sm_89 has no cvt.rn.satfinite.e2m1x2.f32 (sm_100a / sm_120a and later). Device code only,
// used behind BASALT_ADA_DEVICE; tests/kernels/ada/ada_e2m1_round_test.cu checks it against a host reference.
//
// The instruction's function: round to nearest, ties to the even code, on the grid +-{0, 0.5, 1, 1.5, 2, 3, 4, 6};
// magnitudes above 6 (and infinities) saturate to 6. The sign bit is the input's (a value that rounds to zero keeps its
// sign: code 8 for a negative one, which decodes to -0, the same zero in every product). NaN (the quantizers never
// produce one from finite activations) gives the code of 6 with the input's sign bit.
#include <cstdint>

namespace basalt::prefill::ada {

/// one E2M1 code (4 bits) of x, RN-even, saturating
__device__ __forceinline__ unsigned e2m1_rn(float x) {
    const unsigned s = (__float_as_uint(x) >> 28) & 8u;
    const float a = fabsf(x);
    unsigned m;
    if (!(a <= 6.0f)) m = 7u;                                            // > 6, inf, NaN: saturate
    else if (a < 2.0f) m = (unsigned) __float2int_rn(a * 2.0f);          // 0, 0.5, 1, 1.5, 2: codes 0..4 (exact * 2)
    else if (a < 4.0f) m = 4u + (unsigned) __float2int_rn(a - 2.0f);     // 2, 3, 4: codes 4..6 (a - 2 exact)
    else m = 6u + (unsigned) __float2int_rn((a - 4.0f) * 0.5f);          // 4, 6: codes 6, 7 (exact)
    return s | m;
}

/// cvt.rn.satfinite.e2m1x2.f32 d, hi, lo: lo in the low nibble, hi in the high one
__device__ __forceinline__ unsigned short e2m1x2_rn(float hi, float lo) {
    return (unsigned short) (e2m1_rn(lo) | (e2m1_rn(hi) << 4));
}

}  // namespace basalt::prefill::ada
