# WS-FP8 status: block-scaled FP8 (hyper-connections, FP8 GEMMs) on sm_89

Branch `worktree-agent-a633f2499df40969d`, on `ada-sm89` (3a38b22). Every change is additive behind `BASALT_ADA` /
`BASALT_ADA_DEVICE` or in `cmake/ada/fp8.cmake`.

## What changed, file by file

- `include/basalt/kernels/fp8_tma/common.cuh`
  - `mma_fp8_e4m3` (the Blackwell block-scaled MMA with unit UE8M0 scales, i.e. the plain E4M3 product of a 32-wide k
    block): the Ada body converts the E4M3 fragments to f16 (`cvt.rn.f16x2.e4m3x2`, exact) and runs the block as two
    `mma.sync m16n8k16 f16` (FP32 accumulate) from zero, then adds the block's FP32 partial to the caller's sums. The
    fragment bytes k 4q..4q+3 / 16+4q.. map to the f16 MMA's k 2q, 2q+1, 8+2q, 8+2q+1 of each half, the same
    permutation for A and B, so the products are exactly the block's 32. Helpers `ada_e4m3x2_f16x2`, `ada_e4m3_a_f16`,
    `ada_e4m3_b_f16`, `ada_mma_k32_f16`. Why not `m16n8k32 e4m3`: see Deviations 1.
  - mbarrier / TMA helpers (`cta_mbarrier_*`, `cta_fence_reads_before_refill`, `tma_load_2d`): `__trap()` on Ada (no Ada
    kernel reaches them; they only have to compile).
  - `trigger_dependents` / `wait_for_dependencies`: nothing on Ada. `launch_dependent`: no programmatic attribute on Ada
    (plain launch in stream order), WORKSTREAMS item 4.
  - `fp8_e4m3x2_to_bf16x2_bits`: the f16 route on Ada (sm_89 has no `cvt.rn.bf16x2.e4m3x2`).
- `include/basalt/kernels/fp8_tma/fp8_gemm.cuh`
  - `fp8_a8_tma_mma_kernel`: Ada body. Every thread (the producer warp too) stages the k tiles with 16-byte `cp.async`
    into the layout the TMA box writes (`fp8_mma_shared_byte`'s swizzle), S - 1 tiles ahead, tokens past the call
    zero-filled as the tensor map fills them; `__syncthreads` per k tile instead of full/empty mbarriers; the consumer
    warps run the same `fp8_mma_compute_stage`, the split-K partial store and `fp8_finish_mma_tile` epilogue are
    unchanged. Same k order per output in every tier, so a token's bits do not depend on the call length.
  - `launch_fp8_a8_tma_mma`: no tensor maps encoded on Ada.
- `src/models/qwen4exp/kernels/hc_fp8_mix.cu` (`hc_fp8_mix_read`)
  - `down_small_ada`: `down_small` (TMA + mbarriers) on Ada with the same CTA tile, shared layout and MMA chain; all of
    the segment's weight and code tiles requested at once by `cp.async` (tokens past the window zero-filled), same
    token-major partials. `down_small` itself traps on Ada.
  - L2 prefetch in place of PDL weight staging: the combine's launch gets `kPrefetchCtas` (8) extra CTAs that only issue
    `prefetch.global.L2` over the down product's rows; `down_small_ada` prefetches the up product's rows.
  - `Inputs` gets an Ada-only `prefetch` field.
  - All other kernels (`combine_stream_encode`, `finish_small_down`, `grouped_up_kernel`, `combine_stream_down`) run on
    Ada as they are, through the common.cuh primitives.
- `src/models/qwen4exp/kernels/hc_fp8_mix_internal.hpp`: `kStreamColumns` is 0 on Ada: every window takes the encoded
  route (Deviations 3). The stream route stays built and tested (`read_on(Route::Stream)`).
- `src/models/qwen4exp/kernels/hc8_gr.cu`: `hc8_down_ada_kernel`: the down kernel's 4-CTA cluster as one CTA of
  4 x 256 threads, group c doing CTA c's work, partials in the CTA's shared memory, `__syncthreads` for `cl.sync()`;
  same operations in the same order. The cluster kernel traps on Ada; the host launches the Ada kernel (Deviations 2).
- `src/models/qwen4exp/kernels/hc_fused.cu` (and `hc_fused_a3b.cu`, which includes it): mbarrier / bulk / TMA /
  prefetch primitives and the two mbarrier kernels (`hc_fused_kernel`, `hc_wide_x_kernel`) trap on Ada;
  `dev_info().ok` is false on Ada, so `hc_fused_supported()` is false (it passed on a 4090 before: 98 KiB + 1 KiB is
  exactly the opt-in limit), `dec_hc` is off and the reads go `gr_read_group` -> `fused_gr_read_multi` ->
  `hc_fp8_mix_read`. The hc8 copy kernels (`hc8_quant_kernel`, `hc8_dequant_bf16_kernel`) are unchanged and run.
- `src/prefill/fp8_gemm.cu`, `src/prefill/moe_mxfp8.cu` (Gemma 4 / Inkling only): `gemm_kernel` bodies trap on Ada;
  `gemm_segmented` / `run` log an error naming sm_89 and `exit(1)` before any launch (the files' own failure
  convention), so a trap is never launched.
- Tests: `hc_fp8_mix_ref_parity.cu` runs on 8.9 in an Ada build (was: major == 12 only); `hc_fused_parity.cpp` skips
  with 77 and a message on Ada when the fused read is off.
- `cmake/ada/fp8.cmake`: label `ada` on the WS-FP8 tests, `SKIP_RETURN_CODE 77` for `hc_fused_parity`, new test
  `hc8_parity_a3b` (`hc8_parity --a3b`: the A3B widths; the registered `hc8_parity` runs Flash-Next's).

Blackwell equivalence: every changed translation unit (fp8_gemm.cu, hc_fp8_mix.cu, hc8_gr.cu, hc_fused.cu,
hc_fused_a3b.cu, prefill fp8_gemm.cu and moe_mxfp8.cu, i8_gemm.cu and mid_chain.cu which include the changed headers,
and the four tests) was preprocessed for `BASALT_CUDA_CC=120` (host pass and the sm_120 device pass, nvcc's own
preprocessor defines) from 3a38b22 and from this branch, and the token streams compared: identical except the
declarations of `basalt/core/cuda_cc.hpp` (now included by common.cuh, hc8_gr.cu, the prefill files and two tests, as
the base commit does for narrow_bf16.cuh) and the `__LINE__` constants in `FP8_TMA_CUDA_CHECK` / test `CK` messages.

## Tests (RTX 4090, CUDA 13.3, the configure command of CONTRACT.md section 7, build dir `build-ws`)

Linking caveat: the test executables link `libkernels.a`, `libmodel_qwen4exp_kernels.a`, `libprefill_i8.a` and the fp4
library, which contain other workstreams' files that do not compile for sm_89 yet (gdn_window.cu, gdn_prompt.cu,
dense_ops.cu, verify_kernels.cu, i8_gemm.cu, window_gemm_f8.cu, fp4_dense.cu, moe_fp4.cu). For these runs only, I linked
each test with its own ninja link command against archives of the objects that do compile, plus (for hc8_parity,
hc_fused_parity, prefill_hc_up_mix_test) stubs for seven missing symbols (`gdn_prompt_warm`, `gpu_stamp`, `fp4::warm`,
four `i8::` functions) that abort if reached; none was reached. Nothing of this is committed. `fp8_a8_gemm_test` builds
and links normally. The integrator should rerun all of these in the merged build.

| test (ctest name) | command | result |
| --- | --- | --- |
| `hc_fp8_mix_ref_parity` | `ctest --test-dir build-ws -R '^hc_fp8_mix_ref_parity$'` (`hc_fp8_mix_ref_parity`) | PASS, 0 failures. Against the CPU reference: mixed max 0.00439 (limit 3e-2), rms 0.00376 (limit 1e-2), R_out 9.1e-8 (limit 2e-6), inject 5.7e-7 (limit 1e-5). Every bitwise check 0 differences: width invariance T 1..8, in-place vs out-of-place, q8_1 rows, stream vs encoded route at T 1..2, down_small dependent vs plain, 6-read PDL graph chains vs one at a time. |
| `hc_fp8_mix_parity` | `ctest ... -R '^hc_fp8_mix_parity$'` | PASS, 0 window/token mismatches (checksum 9f73750597425952) |
| `fp8_a8_gemm_test` | `ctest ... -R '^fp8_a8_gemm_test$'` | PASS: CPU product at T 1, 20, 33, 200, 300, 4096, 16743 (worst 0.567 of the bound), zero token, same bits at every call length (Thin / Mid / Narrow tiers), nothing past the last token, 100 calls beside copy traffic bitwise (public entry and a 2-CTA/SM schedule) |
| `hc8_parity_a3b` (new) | `ctest ... -R '^hc8_parity_a3b$'` (`hc8_parity --a3b`) | PASS: the hc8 read on the cluster-free down kernel, 1..24 tokens, bitwise token-count/column independence, gr_read bitwise; the prompt products on the copies (sliced vs whole 0) |
| `hc_fused_parity` | `ctest ... -R '^hc_fused_parity$'` (`hc_fused_parity 20 1 8 --check-only --stress 200`) | Skipped, exit 77: "the fused read is off on sm_89 (Ada) builds, skipped" |
| `hc8_parity` | `ctest ... -R '^hc8_parity$'` (Flash-Next widths) | FAIL: "row slices" of the hc down product, sliced vs whole rel 1.6e-5 (limit 1e-5). Not FP8 code: see Known gaps 1. Every hc8 read check passes. |
| `prefill_hc_up_mix_test` | `ctest ... -R '^prefill_hc_up_mix_test$'` (`--no-bench`) | FAIL: `gr_up_mix` not bitwise equal to the two-step path (cuBLAS `Gemm::bf16_w` + `gr_mix_r`) at any width, for the BF16 matrix and the 8-bit copy alike. Passes: CPU reference (gr_up_mix rel 3.2e-7, limit 1e-5), width / position independence (0). Not FP8 code: see Known gaps 1. |

Shapes covered: the hc read at A3B width (hidden 2048, 4 streams, rank 256) for T 1..8 (decode / verify windows); the
encoded route itself takes any window to 512 tokens (scratch size); the prompt hc down product at k 8192, 256 rows,
T 1..16743 with partial tiles.

## Deviations from the contract

1. FP8 MMA through f16 instead of `mma.sync m16n8k32 e4m3` (the contract table's substitution). Measured on the 4090
   (probes in this session, single MMA): `m16n8k32 e4m3` drops every product more than 2^13 below the largest product
   of the same k block (2^7 + 31 x 2^-6 exact, 2^8 + 31 x 2^-6 returns 2^8), and every product more than 2^13 below a
   nonzero accumulator (4 + 32 x 2^-12 returns 4). `m16n8k16 f16` with FP32 accumulate keeps them in both cases (tested
   to 2^15 + 15 x 2^-6 and 2^17 + 16 x 2^-6). The Blackwell code documents its unit-scale block-scaled MMA as FP32
   accumulation of the products, and CONTRACT section 4 forbids lowering precision, so the exact f16 route is used.
   It is the same function on the same fragments; switching back is a change of the Ada body of `mma_fp8_e4m3` only.
   Effect: hc read max error vs the CPU reference 0.0060 -> 0.0044; cost in Performance below.
2. `hc8_gr`: the workstream says to make its cluster path's gate false on Ada; instead the down kernel has a
   cluster-free Ada body (one 1024-thread CTA, the contract's "one larger CTA"), so `hc8_gr_read_multi` works on Ada
   and `hc8_parity` exercises it. Same bits as the cluster kernel's order of operations. It spills a little at 6..8
   tokens (64-register cap at 1024 threads); the A3B pack does not use hc8 copies (its matrices are `hc_fp8`).
3. On Ada `hc_fp8_mix_read` sends windows of 1 and 2 tokens to the encoded route (Blackwell: the stream route). Both
   routes give the same bits (tested), so only time changes: the stream route repeats the combine in each of its 32
   CTAs, which on the 4090 costs more than the whole prefetched encoded chain (table below).
4. Host entry points of `src/prefill/fp8_gemm.cu` / `moe_mxfp8.cu` fail with `log::error` + `exit(1)` (the files'
   existing failure convention) rather than throwing.
5. Test runs used partial archives and abort-stubs for other workstreams' unbuilt objects (Tests, linking caveat).

## Known gaps and open problems

1. `hc8_parity` (default widths) and `prefill_hc_up_mix_test` fail on Ada because of cuBLAS, in
   `src/models/qwen4exp/prefill/gemm.cu` (not in WS-FP8's files): for the 320 x 10240 BF16 product (Flash-Next hc
   width) no cuBLASLt heuristic algorithm with split-K 1 is valid at every probed width on sm_89, so it logs
   "no one algorithm ... cublasGemmEx runs every width" and the BF16 prompt product's bits then depend on the chunk
   width, and it is not bitwise equal to the fused `gr_up_mix` kernel any more. This concerns the BF16 / hc8 prompt
   paths only (Flash-Next, or packs with BF16 hc matrices); the A3B pack's prompt path is `hc_read_f8` +
   `fp8_a8_gemm_f32` + `gr_up_mix_f8`, without cuBLAS. Proposed fix (owner of prefill/gemm.cu): on Ada probe more
   algorithms (cublasLtMatmulAlgoGetIds / more heuristic results) for one that is valid at every width, or route the
   BF16 hc products to the custom kernels. I did not relax either test.
2. `src/models/qwen4exp/prefill/kernels_body.inc` (`gr_up_mix_f8`, the A3B prompt path's hc up product on the FP8
   copies; no workstream owns it) already uses `mma.sync m16n8k32 ... e4m3` with a chained FP32 accumulator
   (`uq_mma`). On sm_89 that drops products more than 2^13 below the running sum (Deviations 1), i.e. lower precision
   than on Blackwell. Suggest the owner use `fp8_tma::mma_fp8_e4m3` (now exact on Ada) or the same f16 route. There is
   no test for `gr_up_mix_f8` / `hc_read_f8`.
3. `fp8_a8_gemm_f32` at small token counts is latency-bound on the 4090: K = 8192 is one serial k loop per CTA and
   T <= 1024 gives at most 32 CTAs for 128 SMs, so 130-150 us whatever T. A fixed split-K for every tier (to keep a
   token's bits independent of the call length) would need a workspace the interface does not have, or an in-CTA K
   split in every tier; not done.
4. The stream route's kernels (`combine_stream_down` + the latent `grouped_up_kernel`) are built and tested on Ada but
   not dispatched to.

## Performance (RTX 4090; the GPU is shared with other engineers' tests, so expect +-0.3 us noise)

hc read (`hc_fp8_mix_ref_parity --bench --reps 31`: us per read, 48 consecutive reads in a graph; cold = the reads
cycle through 24 weight sets, more than L2 holds, which is the decode case: 80 reads of 4 MiB a step):

| T | block hot | block cold | parts hot | parts cold |
| --- | --- | --- | --- | --- |
| 1 | 8.94 | 9.75 | 10.08 | 10.97 |
| 2 | 8.98 | 9.85 | 10.15 | 11.07 |
| 4 | 9.26 | 9.92 | 10.43 | 11.08 |
| 8 | 9.21 | 9.98 | 10.37 | 11.26 |

How it got there (same bench): first working version (stream route at T <= 2, no prefetch, e4m3 MMA): T=1
8.94 / 11.07 / 10.87 / 13.10, T=3 (encoded) 8.40 / 11.54 / 9.58 / 12.73. With the L2 prefetch and every window on
the encoded route (e4m3 MMA): T=1 7.98 / 9.02 / 9.06 / 10.13. With the exact f16 MMA (final): table above, about
+0.9 us. Kernels (nsys medians over the test's single launches, final build): combine_stream_encode 1.8-3.6 us (by
mode), down_small_ada 2.8, finish_small_down 1.5-1.7, grouped_up_kernel 2.75 (5.2 while the E4M3-to-f16 conversion
went through `__nv_cvt_fp8x2_to_halfraw2`, which left a stack frame in that kernel; now an inline `cvt`). The stream
route's down kernel `combine_stream_down`: 6.9-9.3 us at T=1 by mode (experiment: its weight load is about 2 us, its
MMA about 1 us, the rest the combine that each of its 32 CTAs repeats), which is why Ada does not dispatch to it.

Prompt hc down product (`fp8_a8_gemm_test --stress 0 --bench`, k 8192, 256 rows, us a call):

| T | 200 | 300 | 1024 | 4096 | 16743 |
| --- | --- | --- | --- | --- | --- |
| final (f16 MMA) | 132.6 | 149.5 | 150.7 | 159.6 (108 TFLOP/s) | 615.0 (114 TFLOP/s) |
| e4m3 MMA (not kept; GPU ~67% busy with another job then) | 83.8 | 89.9 | 92.6 | 101.5 (169 TFLOP/s) | 355.5 (198 TFLOP/s) |

The f16 route halves the tensor rate (the 4090's f16 rate with FP32 accumulate is half its FP8 rate); per 4096-token
chunk that is about 80 x 58 us = 4.6 ms, and on decode about 0.9 us per read.
