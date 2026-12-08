# WS-I8 status: int8 GEMMs and the dense decode chain (Ada, sm_89)

Branch `worktree-agent-a510c68e6007f3279`, based on `ada-sm89` (3a38b22). Every change is additive (898 lines inserted,
none removed). Checked with `nvcc -E` for sm_120 / `BASALT_CUDA_CC=120`: each changed source preprocesses to the
base commit's code plus `cuda_cc.hpp`'s declarations (`mid_chain.cu` and `iq_kernels.cu` show no difference at all).
The test sources also differ in the `__LINE__` values of their error-print macros, shifted by the added include line.

## What changed, file by file

- `src/prefill/i8_gemm.cu`
  - `gemm_kernel` (TMA, mbarrier transaction counts) has a `__trap()` body under `BASALT_ADA_DEVICE` and is never
    launched on sm_89.
  - New `ada_gemm_kernel<ACfg>`, the Ada body. Every warp issues 16-byte `cp.async.cg` copies into a ring of 64-column
    stages (`commit_group` / `wait_group` / `__syncthreads`). Copies are zero-filled past the tokens and past a
    segment's rows, as the TMA box's out-of-bounds fill is. The math is `gemm_kernel`'s: the same ldmatrix fragments,
    `mma.sync m16n8k32 s8.s8.s32` over the whole K, the same segments and `group` raster, and the same K-split pieces.
    `finish_kernel` is reused unchanged. Every epilogue is kept: Store, Add, StoreBF16, the 16-byte FP32 and BF16 runs,
    the pair stores for strides off 16 bytes, and the split's int32 sums. The scales are read from global memory, not
    from a shared copy; the values are the same. The int32 sums are exact, so each output is bitwise
    `(float) sum * s_token * s_row` whatever the tile or split: the Blackwell kernel's bits.
  - Ada tiles, all 128 weight rows wide:
    - `AdaMid`: 128 tokens, four warps of 64 x 64, two CTAs per SM.
    - `AdaSmall`: 64 tokens, eight warps of 32 x 32, two CTAs per SM.
    - `AdaTiny`: 32 tokens, four warps of 32 x 32, three CTAs per SM.
  - New `ada_plan_of`: picks the tile and K split (1 to 16, only with the workspace) from a cost model fitted on the
    4090. It uses no stream-K and no persistent CTAs: on the 4090 neither paid. `route()` and `gemm_segmented` use it
    under `BASALT_ADA`. `ada_launch` is `launch()` with raw pointers in place of tensor maps.
- `src/models/qwen4exp/kernels/mid_chain.cu`: `mid_chain_init()` returns at once on Ada with an info log. `d.ok`
  stays false, so `mid_chain_supported()` is false, and `record_layer` takes `dense_proj`. `k_mid` gets
  `#elif BASALT_ADA_DEVICE __trap()`; before this, its body was compiled out below sm_90, a silent no-op.
- `src/models/qwen4exp/kernels/dense_tc.cu`:
  - On Ada, `dense_tc_supported` (both forms), `dense_tc_type_on` and `dense_tc_pair_supported` admit only
    `kNativeI8Row` in `dense_sk`'s shapes (n_in 2048 / 4096, n_out % 8, 16-byte weights). Other formats (Q6_K, Q8_0,
    ...) fall to `native_mmvq` in `dense_proj`.
  - `dense_tc()` / `dense_tc_pair()` exit with a message if a call would reach a TMA tile kernel.
  - `dense_tc_mask()` is `1 | 16` on Ada: it drops the mid chain (4) and the QSA halves (8).
  - `dense_tc_l2_prefetch` is a no-op on Ada.
  - The TMA kernels already had `#elif defined(__CUDA_ARCH__) __trap()` bodies.
- `src/models/qwen4exp/kernels/qsa_mid.cu`: `qsa_qproj_half_supported()` is false on Ada. The kernel already trapped
  below sm_90.
- `src/models/qwen4exp/kernels/native_moe.cu` (`dec_moe_combine`), `src/kernels/cuda/gu2.cuh`
  (`launch_dependent_smem`): no programmatic-serialization attribute on Ada.
- `src/kernels/cuda/dense_ops.cu`: `gdn_gating_proj_kernel` (clusters) has a `__trap()` body on Ada. Both
  `gdn_gating_proj` host overloads exit with a message naming sm_89; only `src/dense/forward.cpp` calls them. The rest
  of the file is unchanged and works (see the tests).
- `src/prefill/q8_gemm.cu` (Inkling only): both TMA kernels have `__trap()` bodies; `gemm_segmented` exits with a
  message naming sm_89.
- `cmake/ada/i8.cmake`: `w8a8_head_window_test` (labels gpu, ada) and `i8_gemm_ada_bench` (built, not a test).
- Tests:
  - `tests/kernels/i8_gemm_epilogue_test.cpp`, Ada branches:
    - the sweep `ada_sweep`: T = 1..8 (GEMV) and 9..4096 with odd tails, at the qwen4exp int8 shapes; Store, StoreBF16
      and Add against the CPU reference; with and without the workspace.
    - In `cpu_parity_all` the cases keep their store checks on any route. Every Ada route is searched for and checked:
      the tiny, small and mid tiles, and a K split at T < 33, 33..128 and > 128.
  - `tests/kernels/ada/w8a8_head_window_test.cpp` (new): the int8 head (2048 x 248320) on windows of 9, 12 and 16
    columns through the Ada GEMM, against each column alone through the GEMV (all logits) and against the CPU reference
    (sampled rows).
  - `tests/kernels/ada/i8_gemm_ada_bench.cpp` (new): microbenchmark.
  - `tests/models/qwen4exp/kernels/dense_tc_parity.cpp`: on Ada, runs the int8-row cases (alone, pairs, wide windows,
    swiglu-down) and checks that every other type is refused.
  - `tests/models/qwen4exp/kernels/mid_chain_parity.cpp`: exits 77 on Ada.
  - `tests/kernels/dense_ops_parity.cpp`: skips the `gdn_gating_proj` case on Ada.

## Tests (RTX 4090)

My branch alone (build `build-ws`, configured as in CONTRACT section 7):

| test | command | result |
| --- | --- | --- |
| i8_gemm_epilogue_test | `ctest --test-dir build-ws -R '^i8_gemm_epilogue_test$' --output-on-failure` | Passed (20 s; 219 checks, 0 values differ) |
| w8a8_head_window_test | `ctest --test-dir build-ws -R '^w8a8_head_window_test$' --output-on-failure` | Passed (all logits of windows 9/12/16 = GEMV bits; sampled = CPU) |

The other tests link `kernels` / `model_qwen4exp_kernels`, which hold other workstreams' files that do not compile on
my branch alone. I ran them on a throwaway local octopus merge of my branch with WS-FP4 (015603d), WS-FP8 (033b0cd)
and WS-GDN (3fd19cd). The merge was clean. It was built in `build-int` and the merge branch was deleted afterwards.

| test | command | result |
| --- | --- | --- |
| dense_tc_parity | `ctest --test-dir build-int -R '^dense_tc_parity$'` | Passed: int8-row T-columns bitwise for T 1..40 and 41..256, vs native_mmvq rms ~1e-7, pairs bitwise |
| dense_ops_parity | `ctest --test-dir build-int -R '^dense_ops_parity$'` | Passed (gdn_gating_proj skipped) |
| mid_chain_parity, mid_chain_parity_a3b, mid_chain_hold, mid_chain_hold_abort | `ctest --test-dir build-int -R '^mid_chain'` | Skipped (77) |
| qsa_mid_parity | `ctest --test-dir build-int -R '^qsa_mid_parity$'` | Skipped (77, its existing major < 9 check) |
| q8_gemm_test | `ctest --test-dir build-int -R '^q8_gemm_test$'` | Skipped (77, its existing major < 12 check) |
| i8_gemm_epilogue_test, w8a8_head_window_test | as above, in build-int | Passed |
| window_gemm_parity (uses dense_ops) | `ctest --test-dir build-int -R '^window_gemm_parity$'` | Passed |
| gqa_attn_parity (uses attn_qk_prepare*) | `ctest --test-dir build-int -R '^gqa_attn_parity$'` | Failed, not in WS-I8's code: every attn_qk_prepare case passes; the failure is "decode kernel bits against the frozen hashes: DIFFERENT" (hashes recorded on Blackwell) |
| bf16_chunk_test (uses norm_pack) | `ctest --test-dir build-int -R '^bf16_chunk_test$'` | Failed, not in WS-I8's code: "prefill fp8: the FP8 prompt product has no sm_89 (Ada) kernel" (WS-FP8's prefill fp8 entry point); its rms_norm_quantize checks before it are bitwise |

## Deviations from the contract

1. `gu2.cuh` tests `#if BASALT_CUDA_CC == 89` rather than `BASALT_ADA`. The header is included inside a namespace in
   the middle of `iq_kernels.cu`, so it cannot include `cuda_cc.hpp`; `BASALT_CUDA_CC` is the build's definition that
   `BASALT_ADA` is made from.
2. The Ada GEMM is a separate kernel and has its own planner. The Blackwell plan (128 x 256 tiles, stream-K,
   persistent CTAs, its K splits) was measured slower on the 4090. `route()` therefore reports Ada routes on sm_89.
   The interface and the bits are unchanged; the test's Blackwell route expectations are replaced on Ada.
3. `dense_tc_mask()` is `1 | 16` on Ada, not 0. With 0, `dense_proj` would send n_in 4096 int8 rows to `native_mmvq`
   instead of `dense_sk`. The TMA paths are excluded through `dense_tc_supported` / `dense_tc_type_on` instead.
   For packs with Q6_K / Q8_0 projections, `dense_proj` logs its one-time "fallback: dense_tc projection on
   native_mmvq" line per type.
4. `dense_tc_l2_prefetch` does nothing on Ada (the contract allows `prefetch.global.L2` or nothing).
5. The tests that link the shared libraries were run on a local merge with the other three workstreams (see above),
   not on this branch alone.

## Open problems / gaps

- The cost model in `ada_plan_of` was fitted on this RTX 4090: 128 SMs, 72 MB L2, ~2.6 GHz. It reads the SM count
  at run time, but other Ada cards (fewer SMs, smaller L2) would pick better tiles with a refit. The bits are the same
  on every route.
- A K split on the 128-token tile is never chosen at the qwen4exp shapes, so the tests do not exercise it. It is the
  same template code as the tested splits on the 32- and 64-token tiles.
- An Ada build prints `#177` "declared but never referenced" warnings for the Blackwell-only helpers in
  `i8_gemm.cu` (mbarrier / TMA wrappers). Silencing them would mean touching Blackwell text.
- `gqa_attn_parity` and `bf16_chunk_test` fail on the 4090 outside this workstream (see the table).
- Not measured: the head (`w8a8_head`) speed on windows over 8 columns. It is memory-bound (508 MB of weights);
  correctness is tested.

## Performance (RTX 4090, int8 dense peak ~660 TOPS)

`build-ws/i8_gemm_ada_bench [T ...]`: us per call (best of 5 sets of 10), workspace 64 MB as the engine passes its
scratch. Totals are a prompt chunk's int8 products over 40 layers: qkv+z and ssm_out x30, QSA x10, shared and router x40.
The router shape (K 2048, 256 rows, FP32) is an assumption. Run-to-run spread is about +-5-10% (clocks; the GPU is
shared).

| T | first port: Blackwell plan, BK 64 ring | final: Ada plan + register epilogue | final TOPS |
| --- | --- | --- | --- |
| 128 | 5.95 ms | 2.46 ms | 150 |
| 256 | 6.83 ms | 3.48 ms | 212 |
| 512 | 12.81 ms | 5.17 ms | 285 |
| 1024 | 14.68 ms | 7.90 ms | 373 |
| 2048 | 22.26 ms | 13.59 ms | 434 |
| 4096 | 38.41 ms | 25.51 ms | 462 |

Per shape at T 4096 (final):

| shape | K | rows | route | us | TOPS |
| --- | --- | --- | --- | --- | --- |
| GDN qkv+z | 2048 | 8192+4096 | 128x128 | 426 | 484 |
| GDN ssm_out | 4096 | 2048 | 128x128 | 145 | 473 |
| QSA q/k/v | 2048 | 8192+512+512 | 128x128 | 322 | 480 |
| QSA idx q/k | 2048 | 512+128 | 128x128 | 40 | 265 |
| QSA attn_out | 4096 | 2048 | 128x128 | 145 | 474 |
| shared gate/up | 2048 | 512+512 | 128x128 | 41 | 424 |
| shared down | 512 | 2048 | 128x128 | 25 | 340 |

Notes:

- The large win came from the epilogue. In the first port, early exits before warp shuffles kept the accumulators in
  local memory through the whole main loop (LDL / STL every stage). Branching per store form, with fully unrolled
  loops, keeps them in registers: at K 2048, T 4096 the speed went from 352 to 488 TOPS.
- With the accumulators in registers, a 128 x 256 tile at one CTA per SM (`gemm_kernel`'s shape) reaches about 430
  TOPS, against 488 for 128 x 128 at two CTAs per SM.
- The best single product is ~525 TOPS (K 4096, 12288 rows, T 4096), about 80% of peak.
- At small T the floor is latency: a CTA alone streams K at ~0.7-1.5 us per 128 columns. The planner then splits K,
  because the int32 sums stay in L2.
- `BASALT_I8_RASTER` changes these numbers by under 2%.
