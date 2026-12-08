# WS-GDN status: gated delta-net recurrence on sm_89

Branch `worktree-agent-aa1785f15ee9fbd5e`, based on `ada-sm89` at `3a38b22`. Tested on the RTX 4090 (sm_89, 128 SMs,
72 MB L2, 99 KB opt-in shared memory), CUDA 13.3, the contract's configure command (`build-ws`, `-j 3`).

All acceptance tests pass. The Blackwell code is unchanged: every changed file preprocesses to the same tokens as at
`3a38b22` for `BASALT_CUDA_CC=120`, in the sm_120 device pass, the sm_89 PEER_ADA device pass and the host pass. The
only addition is the content of `basalt/core/cuda_cc.hpp` (macros and a few inline functions), which three of the
files now include, as `narrow_bf16.cuh` and `fp4_cvt.cuh` already do. Checked with `nvcc -E` / `g++ -E`, with
cuda_cc.hpp force-included first so the include order matches (see "How this was checked" at the end).

## What changed, file by file

### `src/kernels/cuda/gdn_window.cu`
- `DM_REC_ADA_CTA` (`BASALT_ADA` and a device pass below sm_90). On Ada, the four cluster blocks of a value head run
  as the four thread rows (`threadIdx.y` = rank) of one 512-thread block. Each row runs `rec_block`'s per-rank code
  unchanged. Three `#elif DM_REC_ADA_CTA` branches in `rec_block` replace the cluster operations:
  - The gates: each row's warps compute their tokens' alpha/beta into shared memory, as the cluster version writes
    them into every rank's shared memory.
  - The cluster barriers become `__syncthreads`.
  - The per-rank sums of squares for the gated RMS norm go into one shared `wsum[t][rank]`, added in rank order as
    before.
  Each thread performs the same operations in the same order, so the bits are the same.
- New Ada-only kernels: `rec_cta_kernel<MAXT, NJ>` (`dec_gdn_rec`, including the 32-row dense tree window that
  `rec_tree32_kernel` handles on Blackwell) and `rec_cta_seg_kernel<MAXT, NJ>` (`dec_gdn_rec_seg`).
  - Dynamic shared memory is `ada_rec_smem` (`AdaRecShared` + 4 x `AdaRecRow`), viewed through `AdaRecView`
    (reference members, so `rec_block` reads it as its `Smem`). The head's q/k rows, L2 partials, gates, sums of
    squares and alpha/beta weights are shared by the four rows. Each row writes the same values there, being the
    same operations on the same inputs.
  - Size: 29 KB at 8 rows / width 2048, up to 90 KB at 32 rows / width 5120 (static_assert <= 99 KB). The opt-in
    attribute is set once per kernel when the size exceeds 48 KB.
- The cluster kernels `rec_kernel`, `rec_tree32_kernel` and `rec_seg_kernel` have `__trap()` Ada bodies and are never
  launched on Ada.
- `seg_conv_kernel`, `rec_split_seg_kernel` and `gates_kernel` use no cluster but sat inside the
  `#if !DM_REC_NO_CLUSTERS` region. They now compile on Ada (`#if !DM_REC_NO_CLUSTERS || BASALT_ADA`).
- Host: under `#if BASALT_ADA`, `dec_gdn_rec` and `dec_gdn_rec_seg` launch the block kernels (`ada_by_width`,
  `ada_launch`). The Blackwell host text sits unchanged in the `#else`. No interface change.

### `src/kernels/cuda/gdn_prompt.cu`
- `mbar_wait`: on Ada, `mbarrier.test_wait.parity` (sm_80) is polled in place of `try_wait.parity` (sm_90).
- `fence.mbarrier_init.release.cluster` is left out on Ada; the following `__syncthreads` publishes the initialized
  barriers within the block.
- The pipeline's barriers carry arrival counts only (`mbarrier.arrive`, `cp.async.mbarrier.arrive.noinc`), which
  sm_80 has; there are no transaction counts. The Ada kernel is therefore the Blackwell kernel's algorithm,
  instruction for instruction, apart from the wait. See deviation 1.

### `src/models/qwen4exp/kernels/verify_kernels.cu`
- `gdn_commit_lazy_kernel`'s read-ahead: on Ada, one `prefetch.global.L2` per 128-byte line replaces
  `cp.async.bulk.prefetch.L2`.

### `src/models/qwen4exp/decode/verify/record_gdn.cpp` (routing only, additive `BASALT_ADA` branches)
- `kAdaSplitRows = 3`. On Ada, the solo window's `dec_gdn_rec` routes switch to `dec_gdn_rec_split` +
  `dec_gdn_rec_norm` (raw output through `v_.y_`, as the existing fork route does) for windows of 3 or more rows:
  - the `pair_ok` route (when not a batch window);
  - the route after the z projection.
- Windows of 1 and 2 rows, and the `pk_z` route (which only handles n <= 2), keep `dec_gdn_rec`, i.e. the block body.
- Both paths write the same bits, so routing by size cannot change an output (shown by `gdn_window_steps_test`).
  Measurements are below.
- The batch window at A3B width already takes `dec_gdn_gates` + `dec_gdn_rec_seg_split` and is unchanged.

### `cmake/ada/gdn.cmake`
New tests:
- `gdn_window_steps_test`
- `dec_gdn_parity_a3b` (the same source with `DEC_GDN_PARITY_A3B`)
- `gdn_chunk_parity_a3b` (`GDN_CHUNK_PARITY_A3B`)

Each is registered with `basalt_gpu_test` and labelled `ada`.

Changes to existing tests:
- `gdn_seg_split_parity` additionally links `model_qwen4exp_kernels` (its sm_89 reference).
- The label `ada` is added to `dec_gdn_parity`, `gdn_seg_split_parity` and `gdn_chunk_parity`.

### Tests
- `tests/kernels/ada/gdn_window_steps_test.cpp` (new). A T-row window followed by the commit of k rows, against T
  one-row windows each followed by its commit, from the same state. Checks are bitwise: every row's h, gate, beta, y
  and q8_1, and the state plus conv history after k rows.
  - Paths: every window path an sm_89 build takes:
    - split + norm with `gdn_commit_layers`;
    - `dec_gdn_rec` (block body);
    - `dec_gdn_gates` + `dec_gdn_rec_seg_split` with `single_in_place`, a one-row segment writing its state in place
      and committed by `gdn_commit_layers_seg`.
  - Sizes: T = 1..8 and 16 (8 for the batch path), with k = T and a random k < T.
  - Geometries: A3B (2048/16/32) and Flash (2560/16/48).
  - Also checked: the three paths against each other, and that outputs were written and the state moved, so that
    two untouched poison buffers cannot pass as equal.
- `tests/models/qwen4exp/kernels/dec_gdn_parity.cpp`: an Ada skip condition (needs 8.9) and the A3B geometry behind
  `DEC_GDN_PARITY_A3B`.
- `tests/kernels/gdn_seg_split_parity.cpp`: an Ada reference that shares no code with the window kernels, plus the
  A3B geometry (sigmoid, SiLU + dst + in place, trees).
  - Per segment, bitwise: gates against `gdn_ab_multi`, raw qkv against the input, and chains of up to 8 rows against
    `gdn_conv_l2_multi` + `gdn_step_norm_multi` + `native_quantize_q8_1` (h, y, y16, q8_1).
  - Longer chains and trees: a double-precision CPU reference, each node along its path (h < 1e-4, y < 1e-3
    relative).
- `tests/models/qwen4exp/prefill/gdn_chunk_parity.cu`: the A3B geometry behind `GDN_CHUNK_PARITY_A3B`, covering:
  - 32 value heads;
  - lengths 1, 2, 3, 5, 7, 15, 16, 17, 31, 33, 100, 255, 1000, 1023, 2047, 4095, 4096, 4099 and 32768;
  - extreme gates;
  - a `check_bf16` of `gdn_recurrence_bf16`, the call the qwen4exp prompt chunk makes, against the CPU reference on
    the same BF16-rounded inputs, plus the exact conv history;
  - a bench line for that call with the int8-plane norm.

## Acceptance tests

Commands run from the worktree root after `cmake --build` of the objects (see deviation 2 for how the test
executables were linked):

```sh
ctest --test-dir build-ws -R "^(dec_gdn_parity|dec_gdn_parity_a3b|gdn_seg_split_parity|gdn_chunk_parity|gdn_chunk_parity_a3b|gdn_window_steps_test|dec_commit_parity|dec_commit_finisher|dec_commit_lazy)$" --output-on-failure
```
Result: `100% tests passed, 0 tests failed out of 9` (126.6 s).

| test | result on the 4090 |
| --- | --- |
| `dec_gdn_parity` (2560/16/48) | PASS. 120 window cases (dec_gdn_rec = block body, split + norm with z on a side stream after qkv and after the q8_1; T = 1..8, five projection-type mixes) bitwise against the per-stage verify kernels; columns independent of T; state untouched; segmented windows bitwise, CPU rel err recurrence <= 3.9e-6; trees vs CPU 2.5e-6; tree split vs block 0; dense-width trees (32 rows) vs CPU 2.5e-6; 12-row commit = 8 + 4 bitwise |
| `dec_gdn_parity_a3b` (2048/16/32) | PASS, the same checks (120/120 window cases bitwise; CPU rel err recurrence <= 2.5e-6, trees 1.7e-6) |
| `gdn_seg_split_parity` | PASS. Every mix bitwise split against `dec_gdn_rec_seg` (the sm_89 block body) at 5120/48, 2560/32 and 2048/32 (A3B), and against the sm_89 reference: per-stage kernels bitwise for chains of up to 8 rows; CPU for 9..16-row chains and trees, max rel err h 1.7e-7, y 2.5e-6 |
| `gdn_chunk_parity` (48 heads) | PASS, 0 failures, worst element 5.9e-3 (bar 1.5e-2) |
| `gdn_chunk_parity_a3b` (32 heads) | PASS, 0 failures over lengths 1..4099 with odd tails, extreme gates and 32768, worst element 7.5e-3 (bar 1.5e-2); BF16 activations: conv history exact, output/state vs CPU rel RMS ~3e-3 |
| `gdn_window_steps_test` (new) | PASS. 98 window-vs-steps cases bitwise (outputs and state) on all three paths, both geometries; the three paths bitwise to each other (2 cross checks) |
| `dec_commit_parity`, `dec_commit_finisher`, `dec_commit_lazy` | PASS (they cover `verify_kernels.cu`; the lazy test runs the read-ahead with the new prefetch) |

Single runs, as in the table: `build-ws/dec_gdn_parity`, `build-ws/dec_gdn_parity_a3b`, `build-ws/gdn_seg_split_parity`,
`build-ws/gdn_chunk_parity`, `build-ws/gdn_chunk_parity_a3b`, `build-ws/gdn_window_steps_test`,
`build-ws/dec_commit_parity [--finisher | --lazy]`.

The gdn_chunk errors (~2.5e-3 relative RMS against both the old FP32 token-serial kernel and the CPU) are the chunked
form's BF16 rounding of q/k and of Delta, which the bars are designed for. The Ada kernel does the Blackwell kernel's
arithmetic.

## Deviations from the contract

1. **Prompt chunk kernel keeps mbarrier phases.** WORKSTREAMS asks for `cp.async` / `__syncthreads` instead of mbarrier
   phases. The kernel's mbarriers are arrival-count barriers fed by `cp.async.mbarrier.arrive.noinc`, all available
   since sm_80; only `try_wait.parity` and the cluster-scope init fence are sm_90. Replacing them with polled
   `test_wait.parity` keeps the warp-specialized pipeline (no block barrier per chunk) and makes the Ada kernel
   compute exactly what the Blackwell kernel computes. A `__syncthreads` ring would have changed the pipeline for no
   gain. A `__nanosleep(64)` back-off in the poll measured the same (1.778 vs 1.768 ms at T = 16384), so the plain
   poll stays.
2. **Test executables were linked by hand.** The libraries the tests link still contain other workstreams' objects
   that fail on sm_89: `kernels` (dense_ops.cu), `model_qwen4exp_kernels` (hc8_gr.cu, hc_fused*.cu), `prefill_i8`,
   `fp8_tma`, `model_qwen4exp_hc_fp8_mix`, `window_gemm`, `prefill_fp4`. So `cmake --build build-ws --target
   dec_gdn_parity` cannot link yet. To run the tests I compiled every object that does build (`ninja -k 0`), made
   archives of those objects outside the tree (`build-ws/partial/`), and ran ninja's own link command for each test
   with those archives substituted. Nothing in the repository depends on this. Once the other workstreams land,
   `cmake --build build-ws --target <test>` links normally and the same `ctest` command applies.
3. **`dec_gdn_rec` / `dec_gdn_rec_seg` get a working Ada body rather than a refusal.** This is the cluster-free
   `dec_gdn_rec` body that WORKSTREAMS offers as an option. Every caller keeps working on Ada:
   - the solo window for T <= 2;
   - `dense/forward.cpp`;
   - the split-mode head map.

   The cluster kernels themselves only trap.
4. The routing threshold is a measured constant (`kAdaSplitRows = 3`), not a single fixed choice: the block body for
   1-2 rows, split + norm from 3.

## Open problems / known gaps

- **Not run in the engine.** The engine and servers were out of scope, so `record_gdn.cpp`'s Ada routes are compiled
  but not exercised end to end. Both routes are bitwise to each other and to the per-stage kernels in the unit tests.
- **The `pair_ok` route depends on WS-I8.** Which solo route the engine takes depends on
  `dense_tc_pair_supported(...)`, which WS-I8 sets on Ada. Both routes are covered here.
- **The block body spills.** With 512 threads, `rec_cta_kernel` is capped at 128 registers and spills to the stack:
  - 160-400 B per thread at MAXT 8-16, 1.1 KB at MAXT 32;
  - the Blackwell split kernel uses 96-192 B.

  That is a large part of why split + norm wins from 3 rows. A leaner body (one row's v/z arrays only in the warps
  that use them, shared conv of q/k) could move the crossover; not attempted.
- **The bench hook.** `DecRecArgs::stamps` indexes by `blockIdx.x`, which in the block body is the head, not
  head * 4 + rank. The engine passes null.
- **Other widths' batch windows.** For widths other than 2048 (not A3B), the batch window takes `dec_gdn_rec_seg`,
  which on Ada is the block body. It is correct (tested) but its speed against the split segment kernels was not
  tuned.
- **`dec_gdn_rec_seg` and `single_in_place`.** The block seg body does not implement `single_in_place`; neither does
  the Blackwell cluster seg kernel (only the split one does), so nothing changes there.

## Performance (RTX 4090)

### Decode window
GDN stage (conv + gates + recurrence + gated norm + q8_1), A3B geometry. Microseconds per layer in a CUDA graph of 12
layers with distinct weights (`dec_gdn_parity_a3b --bench-only`, mask "conv+ab+rec"), three runs, spread under 1%.

| T | per-stage kernels | dec_gdn_rec (block body) | split + norm |
| --- | --- | --- | --- |
| 1 | 6.3 | **5.5** | 7.3 |
| 2 | 8.7 | **7.3** | 8.3 |
| 3 | 11.1 | 9.3 | 9.3 |
| 4 | 12.5 | 11.1 | **10.2** |
| 6 | 18.3 | 15.8 | **13.1** |
| 8 | 22.2 | 19.5 | **15.3** |

Whole layer with K-quant mmvq projections (in + recurrence + out). Here gdnf1 = block body and gdnf3 = split + norm
with z on the side stream, as the engine's fork route.

| T | gdnf1 (µs) | gdnf3 (µs) |
| --- | --- | --- |
| 1 | 36.5 | 37.4 |
| 2 | 38.5 | 38.2 |
| 4 | 43.9 | 41.4 |
| 8 | 67.0 | 60.4 |

### Prompt (`gdn_chunk_parity_a3b --bench`)
Median of 10 runs, one layer, 32 value heads.

| T | old token-serial FP32 (ms) | chunked FP32 in (ms) | BF16 in + int8 plane, the prompt call (ms) | x30 GDN layers (ms) |
| --- | --- | --- | --- | --- |
| 512 | 0.29 | 0.05 | 0.056 | 1.7 |
| 1024 | 0.64 | 0.12 | 0.099 | 3.0 |
| 2048 | 1.29 | 0.25 | 0.223 | 6.7 |
| 4096 | 2.61 | 0.50 | 0.455 | 13.7 |
| 16384 | 10.29 | 1.95 | 1.760 | 52.8 |

That is about 26 TFLOP/s on the state products (32 heads x T x 3 x 2 x 128 x 128).

Stripe width (value columns per block) forced on the 4090: BF16 call, ms.

| T | 8 | 16 | 32 | 64 |
| --- | --- | --- | --- | --- |
| 1024 | 0.159 | 0.105 | **0.097** | 0.108 |
| 4096 | 0.671 | 0.475 | **0.446** | 0.489 |
| 16384 | 2.628 | 1.869 | **1.762** | 1.930 |

The existing (5090) cost model already picks 32 for 32 heads on 128 SMs, so there is no Ada table.

### Lazy commit read-ahead (`dec_commit_parity --lazy --bench`)
The new per-line `prefetch.global.L2` loop reads 47.3 MB with L2 cold in 62.6 µs, 756 GB/s including the launch.

## How this was checked to leave Blackwell unchanged

For each changed file, preprocess it at `3a38b22` and now, with `-DBASALT_CUDA_CC=120` and
`-include basalt/core/cuda_cc.hpp`:
- `.cu` files: `nvcc -E -Xcompiler -P --generate-code=arch=compute_120,code=sm_120`, and again with
  `compute_89,code=sm_89`, the PEER_ADA pass;
- `.cpp` files: `g++ -E -P`.

Then compare the two outputs. Result:
- Identical: gdn_window.cu (sm_120 and sm_89), gdn_prompt.cu (sm_120), verify_kernels.cu (sm_120), record_gdn.cpp,
  gdn_seg_split_parity.cpp, gdn_chunk_parity.cu.
- dec_gdn_parity.cpp: differs only in `__FILE__` strings.
- gdn_prompt.cu and verify_kernels.cu differ in their sm_89 pass, but a Blackwell build never compiles them for
  sm_89: they are not in the PEER_ADA source list, and they did not assemble for sm_89 before.
