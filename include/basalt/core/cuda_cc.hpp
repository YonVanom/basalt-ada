// include/basalt/core/cuda_cc.hpp - the one compute capability this build's kernels are compiled for.
//
// 12.0 is a discrete Blackwell card; 12.1 is the integrated Blackwell GPU of a system-on-chip. The
// build sets BASALT_CUDA_CC (cmake/target_arch.cmake) from CMAKE_CUDA_ARCHITECTURES; every "is this card ours" check
// reads these names, so no file spells the number.
#pragma once

#include <string>

#ifndef BASALT_CUDA_CC
#define BASALT_CUDA_CC 120
#endif

/// BASALT_ADA: this build is the Ada (sm_89, RTX 40) port. Code that needs an sm_90+ feature (thread-block clusters,
/// TMA / cp.async.bulk, mbarrier transaction counts, block-scaled FP4/FP8 MMA) keeps its Blackwell body unchanged and
/// adds an Ada body behind this macro (host code) or behind BASALT_ADA_DEVICE (device code).
#if BASALT_CUDA_CC == 89
#define BASALT_ADA 1
#else
#define BASALT_ADA 0
#endif
/// BASALT_ADA_DEVICE: device code being compiled for a target without the sm_90+ features (true in an Ada build, and in
/// the PEER_ADA sm_89 pass of a Blackwell build). Host passes see 0.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define BASALT_ADA_DEVICE 1
#else
#define BASALT_ADA_DEVICE 0
#endif

namespace basalt::core {

inline constexpr int kCudaCC = BASALT_CUDA_CC;          ///< 120 or 121, or 89 for the Ada (RTX 40) port
inline constexpr int kCudaCCMajor = kCudaCC / 10;
inline constexpr int kCudaCCMinor = kCudaCC % 10;

/// Whether a card of compute capability major.minor runs this build's main kernels.
inline constexpr bool cuda_cc_is_ours(int major, int minor) { return major == kCudaCCMajor && minor == kCudaCCMinor; }

/// "sm_120" / "sm_121", for messages.
inline std::string cuda_cc_name() { return "sm_" + std::to_string(kCudaCC); }
/// "12.0" / "12.1", for messages.
inline std::string cuda_cc_dotted() { return std::to_string(kCudaCCMajor) + "." + std::to_string(kCudaCCMinor); }

}  // namespace basalt::core
