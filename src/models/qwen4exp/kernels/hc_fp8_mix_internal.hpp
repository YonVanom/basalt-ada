// src/models/qwen4exp/kernels/hc_fp8_mix_internal.hpp - the 2048-wide hc read's geometry and its routes past the
// dispatch (hc_fp8_mix.cu), for hc_fp8_mix_parity: a read forced onto one route, and the stream route's kernels alone.
#pragma once

#include "basalt/core/cuda_cc.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"

namespace basalt::kernels::hc_fp8_mix_internal {

constexpr int kWidth = 2048, kRank = 256, kStreams = 4, kTotal = kWidth * kStreams;
constexpr int kDownParts = 16;            // the down product's K segments, an E4M3 activation scale each
#if BASALT_ADA
// Ada (sm_89): every window takes the encoded route. The stream route repeats the combine in each of its 32 CTAs, which
// costs more on the 4090 than the encoded chain (L2-prefetched, see hc_fp8_mix.cu) at 1 and 2 tokens; the two routes
// give the same bits (hc_fp8_mix_ref_parity), so only the time changes.
constexpr int kStreamColumns = 0;
#else
constexpr int kStreamColumns = 2;         // the widest window the dispatch sends to the stream route
#endif
constexpr int kStreamKernelColumns = 2;   // the widest window the stream route's kernels take
#if BASALT_ADA
// Ada (sm_89): the widest window the dispatch sends to the short read (WS-HCS: three kernels, the encoded route's bits;
// faster than the encoded route to 8 tokens on the 4090, slower from about 16). BASALT_HC_READ=old sends every window
// to the encoded route.
constexpr int kShortColumns = 8;
#endif

enum class Route {
    Stream,         // up to kStreamKernelColumns tokens
    Encoded,        // the dispatch's encoded route: down_small a programmatic dependent of the combine
    EncodedPlain,   // down_small a plain launch after the combine
#if BASALT_ADA
    Short,          // Ada: the short read (no finish_small_down kernel), to 64 tokens
#endif
};

/// The read with hc_fp8_mix_read's arguments on `route` (a.xq is not written); false when w_down or w_up has no copy.
bool read_on(const HcFusedArgs& a, Route route, void* stream);

/// The stream route's down kernel, or (`up`) its up kernel, alone as a plain launch on the first scratch slot: the up
/// kernel reads what the down kernel last wrote there. False when w_down or w_up has no copy.
bool stream_kernel(const HcFusedArgs& a, bool up, void* stream);

}  // namespace basalt::kernels::hc_fp8_mix_internal
