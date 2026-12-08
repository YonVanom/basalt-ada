# Ada port — performance workstreams (phase 2)

`CONTRACT.md` still binds every rule (Blackwell code unchanged, additive Ada branches, fixed interfaces, numerics,
determinism, tests, working rules). Start from branch `ada-sm89` (commit c3a201e or later): if your worktree branch is
elsewhere and has no commits of its own, `git reset --hard ada-sm89`.

## What the profile says (RTX 4090, `--kv int8 --ple-io ram`, Nsight Systems, CUDA graphs traced per node)

Reports and per-kernel CSV summaries: `/media/yon/984A54FA4A54D69A/models/qwen4-prof/` (`decode.nsys-rep`,
`prefill.nsys-rep` = 26k-token prompt, `prefill200k.nsys-rep` = 202k-token prompt; `*_cuda_gpu_kern_sum.csv`).

- Decode (380 tokens, 122 verify windows, GPU 96% busy, ~2,250 kernels per window): the hyper-connection reads are 24% of
  GPU time - four kernels per read (`combine_stream_encode` 2.8 us, `down_small_ada` 2.9 us, `grouped_up_kernel` 2.5 us,
  `finish_small_down` 1.6 us), ~320 reads per window (the target's 2 per layer and the drafters' reads).
- Prompt, 202k tokens (12.9 s, 15.7k tok/s): `split_d_kernel` (src/models/qwen4exp/kernels/qsa_prompt_union.cu) 15.6% of
  GPU time at 14.5 ms per call (130 calls), `block_scores_bf16_kernel` 4.0%, `partition_kernel` 2.6%, `union_attn_kernel`
  below them: the prompt attention is ~22% at 200k and ~15% at 26k (7.4 ms per `split_d` call there).

## Measuring

- Timing on the shared GPU: wrap every timing run in `flock /tmp/claude-1000/ada-gpu-bench.lock <command>` so two
  benchmarks never run at once. Parity tests do not need the lock. Report medians of at least 5 runs.
- Keep the unchanged Ada kernels as the baseline in your benchmark (same binary, a switch or both paths built), and give
  before / after numbers.

## Acceptance common to both

- Every existing test that covers the code you touch passes (and the full `ctest` shows no new failure).
- Results are what CONTRACT section 4/5 require; each workstream below states its bitwise bar.
- `docs/ada-port/STATUS-<ws>.md`: what changed, tests with commands and results, before/after timings, deviations.

---

## WS-HCF: one fused hyper-connection read for decode

**Owns:** `src/models/qwen4exp/kernels/hc_fp8_mix.cu`, `hc_fp8_mix_internal.hpp`, the Ada branches of
`include/basalt/kernels/fp8_tma/common.cuh`, the hc tests' sources (additive), `cmake/ada/hcf.cmake` (new; add `hcf` to the
foreach list at the end of CMakeLists.txt).

**Goal:** `hc_fp8_mix_read` on Ada in one kernel (two at most) instead of four, for the decode widths (T = 1..8 and the
batch windows), cutting the per-read cost substantially (today ~9.8 us cold). Kernel boundaries are expensive here because
sm_89 has no programmatic dependent launch: each launch inside the graph costs latency the four tiny kernels cannot hide.
A cross-CTA dependency inside one kernel needs a correct and deterministic pattern (e.g. per-read arrival counters with
`__threadfence` / acquire-release, the dependent stage run by waiting blocks or by the last block to arrive), safe under
CUDA graph replay and reset for the next read, and it must not deadlock when fewer blocks are resident than launched.

**Bitwise bar:** every output of the fused read is bit-for-bit identical to the current four-kernel Ada path, for every
width, route and in-place mode (the arithmetic and its order stay the same; only the kernel structure changes). Prove it
with a new test that runs both paths on the same inputs (A3B width, random and adversarial data, T 1..8, batch windows,
graph replay of 100+ consecutive reads) and compares bits; `hc_fp8_mix_ref_parity` and `hc_fp8_mix_parity` still pass.

**Report:** per-read time cold and hot for T = 1, 2, 4, 8, old vs new (the `hc_fp8_mix` bench or your own graph of 48
reads, as WS-FP8 measured).

---

## WS-ATTN: prompt attention at long context

**Owns:** `src/models/qwen4exp/kernels/qsa_prompt_union.cu`, `qsa_prompt_attn.cu`, `qsa_prompt_attn_body.inc`,
`qsa_select*.cu`, `qsa.cu` / `qsa_topk_part.cu` (the prompt side of block scores / partitioning only), their tests'
sources (additive), `cmake/ada/attn.cmake` (new; add `attn` to the foreach list at the end of CMakeLists.txt).

**First:** understand what `split_d_kernel`, `union_attn_kernel`, `block_scores_bf16_kernel` and `partition_kernel`
compute (the QSA sparse attention with its indexer: 10 attention layers, 2 KV heads, pooled blocks of 4 cells, top 512
pools) and why `split_d` costs 7.4 ms per call at 26k and 14.5 ms at 200k. Build a microbenchmark with the engine's real
shapes (int8 KV, the prompt chunk sizes the engine uses - see the prefill planner - and contexts of 32k, 128k, 512k and
1M) and find where its time goes (Nsight Compute on the 4090 is available: `ncu`). Write the analysis into the status
file before optimising.

**Goal:** make these kernels substantially faster on the 4090 at long contexts (>= 128k), for example by better tiling
or occupancy for sm_89's 99 KiB shared memory and 64K-register file, by removing redundant work, or by restructuring
`split_d`. Report time per call and the whole prompt attention per chunk at each context length, old vs new.

**Bitwise bar:** outputs bit-for-bit identical to the current Ada kernels where the arithmetic order can be kept. If a
faster schedule must change the summation order, the result must still match the existing parity tests' reference
within their tolerances, must not depend on the prompt chunk width or on where a chunk boundary falls (a row's bits
equal across chunkings - test it), and the change must be called out in the status file so the integrator can run the
wikitext and identity gates on it. Never relax a tolerance.
