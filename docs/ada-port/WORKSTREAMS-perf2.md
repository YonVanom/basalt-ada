# Ada port — performance workstreams (phase 3)

`CONTRACT.md` binds every rule (Blackwell code unchanged, additive Ada branches, fixed interfaces, numerics,
determinism, tests, working rules). Start from branch `ada-sm89` (commit after ce54487): if your worktree branch is
elsewhere and has no commits of its own, `git reset --hard ada-sm89`. Read `WORKSTREAMS-perf.md` (the profile) and the
phase-2 status files `STATUS-attn.md` and `STATUS-hcf.md`: they hold measurements and lessons you need.

## Lessons from phase 2 (do not repeat them)

- Kernel boundaries inside CUDA graphs cost ~0.06 us on this card: fusing kernels only pays when it removes work or
  memory traffic, not launches (STATUS-hcf.md).
- A static `__shared__` variable next to a large dynamic shared block can shift it off a 128-byte boundary and halve
  cp.async throughput (STATUS-attn.md). Check this in any kernel you touch.
- Nsight Compute has no access to the performance counters for this user; use Nsight Systems, CUDA events and
  microbenchmarks.
- A stale build directory once produced a nondeterministic engine. Validate on a clean build directory.

## Bitwise bar (all three workstreams)

Every output of the code you change is bit-for-bit identical to the current Ada path for every input the engine can give
it (keep the arithmetic and its order). Prove it with a test that runs old and new on the same inputs at the engine's
real shapes, random and adversarial data, odd sizes, and compares bits. Keep the old path selectable (a runtime switch
or both built) until the integrator has run the end-to-end gates.

## Measuring on a shared GPU

The user's desktop (browser, other programs) also uses the GPU, so absolute timings drift by 10-20%.

- Every speed claim is an A/B in the same binary, old and new alternated (ABAB...), at least 5 pairs, median of each,
  under `flock /tmp/claude-1000/ada-gpu-bench.lock <command>` so two agents never time at once.
- Report the GPU's other load during the runs (`nvidia-smi` utilization before each pair).
- Parity tests do not need the lock.

## Deliverable

Commits on your branch (`Ada port (<WS>): ...`, ending with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`),
`docs/ada-port/STATUS-<ws>.md`, and a final message with: branch and final commit, files changed, tests and results
(including the full ctest summary line of a clean build), A/B timings, deviations, open problems.

---

## WS-SEL: token selection at long context

**Why:** at 512k-1M context the selection kernels lead the prompt time: per 16k-query chunk `block_scores_bf16`
1.07 / 4.63 / 19.8 / 45.0 ms and `topk_part` 1.35 / 3.89 / 16.3 / 34.1 ms at 32k / 128k / 512k / 1M
(STATUS-attn.md). WS-ATTN found the FP32 score rows (17 GB per chunk at 1M) make a DRAM round trip because
`src/models/qwen4exp/prefill/qsa.cpp` sizes its windows for the RTX 5090's L2 (the 4090 has 72 MB of L2).

**Owns:** `src/models/qwen4exp/prefill/qsa.cpp` (Ada branches), the prompt-side block-score and partition / top-k
kernels (`qsa.cu`, `qsa_topk_part.cu`, `qsa_select*.cu`, as far as the prompt uses them), their tests (additive),
`cmake/ada/sel.cmake` (new; add `sel` to the foreach list at the end of CMakeLists.txt).

**Goal:** substantially faster selection at 128k-1M on the 4090: windows sized so the score rows stay in L2, or a fused
score-and-select entry point, or better kernels - measured choice. The selected pools (ids, order, ties) and therefore
every downstream output must be identical. Report per-chunk selection time at 32k / 128k / 512k / 1M, old vs new.

---

## WS-MOE: the prompt's expert path

**Why:** in a 26k-token prompt the expert path is ~42% of GPU time: `mul_mat_q` (MMQ) 27% at ~95 TFLOP/s (the 4090's
int8 tensor-core peak is ~660 TOPS), `quantize_mmq_q8_1` 3%, `copy16_group` 3%, `swiglu` 2.5%, `moe_combine_kernel`
6% (~1 ms a call, memory-bound on FP32 expert outputs); ~33% at 200k. The engine routes every chunk's NVFP4 experts
through MMQ on Ada (STATUS-fp4.md: an FP4->f16 tensor-core GEMM was slower than MMQ).

**Owns:** `src/prefill/moe_mmq.cu`, `src/prefill/mmq/*` (the NVFP4 instance and the shared MMQ code, Ada branches),
`src/models/qwen4exp/prefill/expert_mmq.cpp` and the expert-path kernels of `src/models/qwen4exp/prefill/kernels*.cu/inc`
(`moe_combine*`, `swiglu`, gathers; Ada branches), their tests (additive), `cmake/ada/moe.cmake` (new; add `moe`).

**Goal:** a faster expert path for prompt chunks of 1k-16k tokens at qwen4exp's expert shapes (hidden 2048, expert FF
512, 256 experts top-8): MMQ tile configurations tuned for sm_89 (check which configuration the code picks on sm_89 and
whether it was meant for another architecture), less traffic around it (quantize, gather, swiglu, combine), or a better
kernel. Integer accumulation is exact, so bitwise results are achievable; the float epilogues and the combine must keep
their order. Report per-layer expert time at 1k / 4k / 16k tokens per chunk, old vs new, and the whole-chunk effect.

---

## WS-HCS: a shorter hyper-connection read for decode

**Why:** the decode hyper-connection read is 24% of decode GPU time (~320 reads per verify window, ~8.7-10 us each).
Its four stages are each latency-bound (STATUS-hcf.md: combine 2.34, down 2.75, finish 1.54, up 2.24 us). WS-HCF's best
idea: remove the finish stage - down CTAs own 8 rank rows across all K segments, and the up CTAs quantize the rank
vector themselves as `grouped_up_kernel`'s Latent path already does bit-identically - estimated -1.5 us per read, not
measured. The fused kernel of WS-HCF is on branch `worktree-agent-a9cd48bfb33fa576e` for reference (not merged).

**Owns:** `src/models/qwen4exp/kernels/hc_fp8_mix.cu`, `hc_fp8_mix_internal.hpp`, the Ada branches of
`include/basalt/kernels/fp8_tma/common.cuh`, the hc tests (additive), `cmake/ada/hcf.cmake`.

**Goal:** a measurably shorter decode hc read on the 4090 for T = 1..8 (cold and hot weights), bit-identical to the
current Ada path; any other latency cut you find in the stages counts too. Report per-read time old vs new.

---

## WS-HCB: one hc read per window instead of one per token (follow-up of WS-HCS)

**Why:** on Ada the A3B decode issues an n-token window's hyper-connection reads as n separate T = 1 reads
(`src/models/qwen4exp/kernels/fused_gr.cu:80`, `a3b_read_multi`: `for (t ...) a3b_fp8_read(a[t], stream)`, and the
equivalent in `gr.cu`), which is where most of the ~320 reads per verify window come from. WS-HCS measured one T = 4 read
at ~7.5 us against 4 x 7.0 us (STATUS-hcs.md), and the read's bits do not depend on the window width (its tests).

**Owns:** `src/models/qwen4exp/kernels/fused_gr.cu`, `gr.cu`, `fused_gr_body.inc` (Ada branches), the callers' argument
setup in `src/models/qwen4exp/decode/verify/` and `decode/mtp/` only where needed to pass a window to one read
(additive Ada branches), their tests (additive), `cmake/ada/hcb.cmake` (new; add `hcb`).

**Goal:** an n-token window's reads as one `hc_fp8_mix_read` of width n (or as few as the arguments allow) wherever the
per-token arguments are uniform (same weights, rows at a fixed stride); check this, and keep the per-token loop as the
fallback where they are not. Optionally, WS-HCS's second idea: issue the next read's weight prefetch earlier
(`HcFusedArgs::pf`). Bitwise bar as above: the window's outputs identical to the per-token reads. Report decode
read time per verify window (old vs new) and, from a microbenchmark of the decode layer if you can build one, its
effect per window.
