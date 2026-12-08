// tests/kernels/ada/fp4_route_test.cpp - Ada port (WS-FP4): every prompt chunk's NVFP4 experts take the MMQ route on
// sm_89. The route is decided by FP4_MIN_TOKENS (src/models/qwen4exp/prefill/layout.hpp): experts.hpp's `fp4_l` needs
// T >= FP4_MIN_TOKENS, and layout.cpp sizes MMQ's planes (group_rows_cap, moe_bufs) for every row of a chunk below it.
// This checks that predicate, the same expression experts.hpp evaluates, for chunk lengths 1..65,536 (1,536 named), and
// that the FP4 tensor-core entry points report no TMA fit on this build. Host only; exits 0 or 1.
#include "models/qwen4exp/prefill/layout.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <cstdio>

using basalt::prefill::detail::FP4_MIN_TOKENS;

namespace {
// experts.hpp: fp4_l = use_mmq && lay.native && NVFP4 gate/up && NVFP4 down && tail != 0 && T >= FP4_MIN_TOKENS.
// The format terms are all true for the published pack, so the chunk length alone decides.
bool fp4_route(int64_t T) { return T >= FP4_MIN_TOKENS; }
}  // namespace

int main() {
    int bad = 0;
    for (int64_t T = 1; T <= 65536; ++T)
        if (fp4_route(T)) {
            if (bad++ < 4) std::printf("FAIL: a %lld-token chunk takes the FP4 tensor-core route\n", (long long) T);
        }
    std::printf("1536-token chunk: %s route\n", fp4_route(1536) ? "FP4 tensor-core" : "MMQ");
    if (fp4_route(1536)) ++bad;
    // the qwen4exp expert widths (shape.hpp kA3b: hidden 2048, expert ff 512): no TMA kernels on sm_89
    const int n = (int) basalt::models::qwen4exp::kA3b.embd, ff = (int) basalt::models::qwen4exp::kA3b.ff;
    if (basalt::prefill::fp4::tma_fits(n, ff)) {
        std::printf("FAIL: fp4::tma_fits(%d, %d) is true on sm_89\n", n, ff);
        ++bad;
    }
    std::printf("%s (FP4_MIN_TOKENS %lld)\n", bad ? "FAIL" : "OK", (long long) FP4_MIN_TOKENS);
    return bad ? 1 : 0;
}
