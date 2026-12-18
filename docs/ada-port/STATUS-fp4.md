# WS-FP4 status: prompt experts, prompt attention, DFlash 2 window GEMMs (Ada, sm_89)

Branch `worktree-agent-a612ddda203bb9cd3`, based on `ada-sm89` at 3a38b22. Built with the contract's configure command
(`build-ws`, ccache launchers, `-j 3`) and tested on the RTX 4090.

## Result in one paragraph

On sm_89 every qwen4exp prompt chunk's NVFP4 experts take the MMQ route (`FP4_MIN_TOKENS` is `INT64_MAX`). `moe_fp4.cu`
and `fp4_dense.cu` compile for sm_89. The two non-TMA NVFP4 expert GEMMs in `moe_fp4.cu` (`gemm_kernel`,
`batch_gemm_kernel`) now have working sm_89 bodies: the codes are dequantized to f16 exactly and multiplied with
`mma.sync m16n8k16` f16 and FP32 accumulation. Their tests pass against the CPU references. They are **not** routed for
qwen4exp, because a benchmark at 1,024 / 2,048 / 4,096 tokens shows that MMQ in place is faster (numbers below). The TMA
kernels, `gemm_kernel_256` and the dense W4A4 kernel keep `__trap()` bodies, and their host entry points cannot reach
them on sm_89. `window_gemm.cuh` and `narrow_bf16_parity` use `ada::mul_bf16x2`. The prompt attention passes on 8.9
unchanged with int8, fp16, q4_0 and NVFP4 KV.

## Changes, file by file

- `src/models/qwen4exp/prefill/layout.hpp`: `FP4_MIN_TOKENS = INT64_MAX` under `BASALT_ADA`, and `#include
  "basalt/core/cuda_cc.hpp"` plus `<cstdint>`. experts.hpp's `fp4_l` and `fp4_fused_l` are then never true. layout.cpp
  (WS-FP4 does not own it) sizes every buffer from the same constant: `group_rows_cap` returns `T * K`, the MMQ planes
  cover every row, and `fp4_fused_layout` is false. None of these expressions overflows: the `FP4_MIN_TOKENS - 1` terms
  are either reached only when `T >= FP4_MIN_TOKENS`, which never happens, or sit under a `min` with T. The `fp4_pack()`
  terms in `moe_bufs` still take a `max` with the FP4 plane sizes. Those are smaller than MMQ's q8_1 planes at these
  widths, so no buffer grows.
- `src/prefill/moe_fp4.cu`
  - Quantizers: the two `cvt.rn.satfinite.e2m1x2.f32` sites use the software rounding in `ada_e2m1_round.cuh` on
    sm_89. This covers `quantize`, `quantize_tokens*`, `quantize_f16` and `quantize_bf16_kernel`.
  - `gemm_kernel` and `batch_gemm_kernel` get an sm_89 inner loop, `ada_ktile`. The tiles, the cp.async pipeline, the
    shared-memory layout and the epilogues are the Blackwell kernels' own.
    - In each 64-value step a thread takes the same two 32-bit code words per row that the Blackwell B fragment reads,
      on both operands. It multiplies the codes by the UE4M3 sub-block scale to get exact f16 values: E2M1 x UE4M3 has
      at most 6 significant bits, |v| <= 2688, and the smallest non-zero value is 2^-10.
    - It issues four `m16n8k16` f16 MMAs, so each MMA's k slice pairs the same values on both sides. The UE4M3 scale
      reading matches the Blackwell MMA: bit 7 ignored, 0x7F read as 0. The per-token FP32 scale stays in the epilogue.
    - A row's FP32 sum runs in a fixed order, independent of tile, block, batch and neighbours. The tests check this
      bitwise.
  - The TMA kernel `tma::kernel` and `gemm_kernel_256` get `__trap()` bodies.
  - Host side: `tma_fits()` returns false on Ada, so `run_batch` takes the batch kernels. `run()` sets `wide = false` on
    Ada, so a two-term product takes the 128-row kernel and not `gemm_kernel_256`.
  - The Ada device code includes `ada_e2m1_round.cuh` and `../kernels/cuda/fp4_cvt.cuh`.
- `src/prefill/ada_e2m1_round.cuh` (new, used on sm_89 only): FP32 to E2M1, rounded to nearest with ties to the even
  code and saturating at 6, plus the x2 packing in the cvt's nibble order.
- `src/prefill/fp4_dense.cu`: the TMA / FP4-MMA `kernel` gets a `__trap()` body on sm_89. Its quantizer uses the
  software rounding. On Ada, `launch()` (called by every `product*` and `swiglu` entry point) logs `fp4 dense: ... needs
  sm_120 FP4 tensor cores (this build: sm_89)` and exits(1), the file's existing failure style, and never launches the
  trap.
- `src/kernels/cuda/window_gemm.cuh`: `bf16x2_mul` uses `ada::mul_bf16x2` on sm_89.
- Tests (additive `BASALT_ADA` branches):
  - `tests/kernels/narrow_bf16_parity.cu`: the reference multiply uses `ada::mul_bf16x2` on sm_89.
  - `tests/kernels/moe_fp4_tma_test.cpp`: on Ada it requires `tma_fits()` to be false and runs `run_batch` on the batch
    kernels.
    - The down rows are FP32, because `dm16` is used only with TMA, exactly as `expert_fp4.cpp` sets it. The test's
      BF16 rows are those FP32 rows rounded.
    - `moved` also compares the FP32 rows bitwise.
  - `tests/models/qwen4exp/prefill/prefill_fp4_test.cpp`: on Ada the down product is also checked against the A4
    rounding of the GPU's own H, with RMS 1e-4. Against the double H's rounding the RMS tolerance is 2.5e-4 instead of
    1e-4; see the deviations section.
  - `tests/kernels/fp4_dense_tma_test.cpp`: skips with 77 and a message on Ada.
- New tests and bench (`cmake/ada/fp4.cmake`, label `ada`):
  - `tests/kernels/ada/ada_e2m1_round_test.cu`: the software rounding on all 2^32 floats against an independent
    nearest-value reference, plus packed pairs against host-computed bytes. A negative control, with the tie rule
    removed from the reference, reports 8 mismatches, so the sweep does detect errors.
  - `tests/kernels/ada/fp4_route_test.cpp`: experts.hpp's chunk-length condition for T = 1..65,536 shows a 1,536-token
    chunk on the MMQ route, and `fp4::tma_fits(2048, 512)` is false.
  - `tests/kernels/ada/fp4_expert_bench.cpp` (an executable, not a test): times one qwen4exp expert layer on MMQ in
    place, MMQ gathered, the FP4 group path and the FP4 batch path.

## Tests

### Registered in ctest

Command: `ctest --test-dir build-ws -R "^(ada_e2m1_round_test|fp4_route_test|prefill_mmq_nvfp4_test|narrow_bf16_parity|moe_fp4_tma_test|prefill_fp4_test)$"`.
All 6 pass on the 4090 (54.7 s).

| Test | Result |
| --- | --- |
| `prefill_mmq_nvfp4_test --no-bench` | PASS. MMQ vs same-rounding reference: RMS 5.3e-5. |
| `narrow_bf16_parity` | OK, 0 failures. |
| `moe_fp4_tma_test` | All ok, on the Ada batch kernels. |
| `prefill_fp4_test --no-bench` | PASS. |
| `ada_e2m1_round_test` | 0 mismatches on all 2^32 floats. |
| `fp4_route_test` | "1536-token chunk: MMQ route", OK. |

`moe_fp4_tma_test` in detail:
- Token planes are bitwise equal to the CPU rounding, with negative zeros included.
- H worst error: 3.8e-3 of the row maximum. H scales are bitwise equal.
- FP32 down rows: worst row relative RMS 5.0e-7.
- Rows are bitwise equal under the moved routing.
- Zero tokens give zero rows, and nothing is written past the last row.

`prefill_fp4_test` in detail:
- Gate/up against the A4 reference: RMS 2.8e-7.
- Down against the A4 rounding of the GPU's own H: RMS 6.7e-8, worst row 1.1e-6.
- Down against the double H's rounding: RMS 1.46e-4.
- Group runs and splits are bitwise equal to the absolute-row sequence.
- Output does not depend on tile or neighbours.

### Built and run outside ctest

`window_gemm_parity`, `qsa_prompt_attn_parity` and `fp4_dense_tma_test` cannot link in this branch yet. Their
libraries (`kernels`, `model_qwen4exp_kernels`) contain other workstreams' files that do not compile on sm_89:
`gdn_window.cu`, `gdn_prompt.cu`, `dense_ops.cu`, `verify_kernels.cu`, `hc8_gr.cu`, `hc_fused*.cu`, `i8_gemm.cu`.

I linked each test object by hand from every object that does compile, plus local link-only stubs for the missing
symbols, and ran it on the 4090. The stubs are not in the branch:
- `rms_norm_rows` came from a scratch copy of `dense_ops.cu` with only its cluster kernel replaced by a trap.
- `gdn_prompt_warm` and `i8::plane_scales` are abort stubs that the tests never call.

| Test | Result |
| --- | --- |
| `window_gemm_parity` | "all passed", rc 0, 35 s. Every F8, FP4, BF16 and Q8 case, including the DFlash 2 drafter products in Q8 and NVFP4, rows bitwise across T, and `norm_pack`. |
| `qsa_prompt_attn_parity 32768 2048 1` | "FAILURES: 0". PASS for int8 (ctx 32768 / 1500 / 2100), fp16, q4_0 (32768 / 1500) and NVFP4 (32768 / 1500, both gated entries). |
| `fp4_dense_tma_test` | SKIP, rc 77. |

`qsa_prompt_attn_parity` detail:
- int8 at 32768: new kernel vs FP64 3.3e-3 (0.0011 of the output scale), batch-independent, 10.2x faster than the old
  kernel.
- NVFP4 at 32768: 0.0007 of scale, 9.5x faster.

Once the other workstreams land, the integrator should rerun these three through ctest.

### Blackwell unchanged

I preprocessed `moe_fp4.cu`, `fp4_dense.cu`, `window_gemm{,_f8,_nvfp4}.cu` and `narrow_bf16_parity.cu` with
`BASALT_CUDA_CC=120`, sm_120a, for the host pass and the device pass (`__CUDA_ARCH__=1200`), at 3a38b22 and at HEAD.
The window GEMM sources and `narrow_bf16_parity.cu` are identical. `moe_fp4.cu` and `fp4_dense.cu` differ only by the
declarations of the newly included `basalt/core/cuda_cc.hpp`, a namespace of `constexpr` constants and two functions
that nothing calls. `git diff 3a38b22 -- src tests` deletes no line.

## Performance

`build-ws/fp4_expert_bench 1024 2048 4096` runs one qwen4exp expert layer: kA3b hidden 2048, ff 512, 256 experts, top
8, uniform random routing, synthetic weights. The cells below are µs per layer / TFLOP/s.

| Tokens | MMQ in place | MMQ gathered | FP4 group (Ada GEMM) | FP4 batch (Ada GEMM) |
| --- | --- | --- | --- | --- |
| 1024 | 1113 / 46.3 | 1383 / 37.3 | 1624 / 31.7 | 1295 / 39.8 |
| 2048 | 1507 / 68.4 | 1854 / 55.6 | 2332 / 44.2 | 1746 / 59.0 |
| 4096 | 2176 / 94.7 | 2779 / 74.2 | 3863 / 53.4 | 2684 / 76.8 |

- These are the second run. In the first run, which started while the shared GPU was 30% busy, every cell was within
  about 10%. At 4096 the four routes measured 2199 / 3034 / 4276 / 2859 µs; at 8192, run once only, 3692 / 4824 /
  6161 / 4780 µs.
- An nsys profile at 4096 tokens puts the Ada batch gate/up GEMM at about 81 TFLOP/s and its down GEMM at about
  74 TFLOP/s. MMQ's `mul_mat_q` runs its products at about 114 TFLOP/s (int8 tensor cores).
- Decision: qwen4exp keeps the MMQ route at every chunk length, because the Ada FP4 GEMM does not beat MMQ.
  - The FP4 batch path, which the Blackwell routing takes on the streamed walk, is 3 to 7% faster than MMQ gathered,
    the streamed walk's MMQ form. That walk is bound by PCIe expert streaming.
  - The FP4 group path, which the Blackwell routing takes on the resident and staged walks, is 1.5 to 1.8x slower than
    MMQ in place.
  - One threshold, `FP4_MIN_TOKENS`, switches both walks.
- Precision: MMQ is W4A8 (q8_1 activations), above the Blackwell path's W4A4 for chunks of 1,024 tokens or more.
- The kernels' f16-MMA peak is 165 TFLOP/s against MMQ's int8 tensor cores. A redesign could close part of the gap:
  dequantize the activation tile once into shared memory instead of in each of the 4 warps of a row group, and use more
  than 8 warps per SM. I did not attempt it.

## Full-rate tensor cores (gpu-unlock), re-measured 2026-12-18

GeForce Ada cards run f16/bf16/tf32 FP32-accumulate tensor math at half rate. `Zagitta/gpu-unlock` 2.0.0 lifts that
cap at boot (the stock driver still binds). On this 4090 it doubled the raw rate (f16 170 -> 348 TFLOP/s, bf16 172 ->
348, tf32 84 -> 174; int8 unchanged at ~696 TOP/s). The FP4 GEMM bodies use f16 MMA on dequantized codes, so they
benefit; MMQ is int8 and does not. Same bench, same shapes; µs per layer / TFLOP/s, half-rate from the table above:

| Tokens | MMQ in place | FP4 group (half -> full) | FP4 batch (half -> full) |
| --- | --- | --- | --- |
| 1024 | 1057 / 48.8 | 1624 / 31.7 -> 1402 / 36.8 | 1295 / 39.8 -> 1075 / 47.9 |
| 2048 | 1310 / 78.7 | 2332 / 44.2 -> 1976 / 52.2 | 1746 / 59.0 -> 1358 / 75.9 |
| 4096 | 2192 / 94.0 | 3863 / 53.4 -> 3090 / 66.7 | 2684 / 76.8 -> 2377 / 86.7 |
| 8192 | 4094 / 100.7 | -> 4960 / 83.1 | -> 3872 / 106.5 |
| 16384 | 7064 / 116.7 | -> 8188 / 100.7 | -> 7233 / 114.0 |

- Decision unchanged: qwen4exp keeps the MMQ route. The unlock makes the FP4 f16 path 15-30% faster, but MMQ (int8,
  unaffected) is still faster at every chunk length the resident walk uses, and the resident walk takes the FP4 **group**
  path, which loses to MMQ in place at every size. The FP4 batch path (streamed walk only, which this machine's
  fully-resident experts never take) ties or wins only at 8192.
- The half-rate ~81 TFLOP/s on a 165 peak already said the kernel is bound by the dequant and shared-memory traffic,
  not the MMA; doubling the MMA rate confirms it, since the path gained far less than 2x. The redesign noted above (one
  shared-memory dequant per tile, more warps per SM) is now the only route to the full-rate gain and was still not
  attempted.
- A whole-engine `basalt-bench` (stock model, int8 KV, 5 reps) moved within run-to-run noise with the unlock on:
  prompt 16k-128k +0.8 to +2.7%, decode conv +0.8%, struct -0.9%, prose -1.6%.

## W4A16 expert kernels for full-rate tensor cores (`moe_fp4_ada.cu`), 2026-12-19

The redesign noted above is done as a new kernel pair. qwen4exp takes it for the streamed walk's chunks when the f16
tensor cores run at the full rate. Off: `BASALT_ADA_FP4A=0`. On without the rate test: `BASALT_ADA_FP4A=1`.

**Design**

- The weights stay NVFP4 in place. The kernel multiplies them exactly: an E2M1 code times its UE4M3 scale has at most
  6 significant bits.
- The activations are 16-bit rows, not FP4 or q8_1 (W4A16). Gate/up reads the layer's FP16 rows (`mixed_h`) through
  the routed rows' token table. It writes the SwiGLU as bf16 rows. Down reads these rows and writes FP32 rows to `Dm`.
  The down product uses bf16 operands because bf16 has the FP32 exponent range.
- One block is 256 rows of an expert x 128 weight rows, 16 warps (one warp: 64 tokens x 32 weight rows), one block for
  each SM. A k-tile is 64 values. The activations and the weight bytes arrive by cp.async, two stages.
- Each thread dequantizes one 16-value sub-block of the weight tile into shared memory, one time for each k-tile. The
  inner loop is then 6 `ldmatrix` and 16 `mma.sync m16n8k16` for each 16 values.
- A row's FP32 sum runs over k in a fixed order. It does not depend on the block, the batch or the other rows.
- `fp4a::usable()` measures the f16 MMA against the int8 MMA one time for each device (about 2 ms). A GeForce card
  without the unlock gives a ratio near 2 and keeps MMQ.
- The engine route is `Experts::a16_fused()` (expert_fp4.cpp), a copy of `fp4_fused()`'s walk. It uses MMQ's buffers:
  the grouping tables in `GU`, the bf16 rows in `H`. No layout changes.

**Why the first Ada FP4 kernels were slow.** A warp runs its instructions in sequence. All 8 warps of a block
dequantized both operands in registers for each 64-value step, and the tensor cores waited. Measured: 8 warps reach
338 TFLOP/s on MMAs alone, and the inner step of this kernel (6 `ldmatrix`, 16 MMA) reaches 340 TFLOP/s alone.

**One expert layer** (`fp4_expert_bench`, µs / TFLOP/s, full-rate tensor cores, 128 experts for each launch):

| Tokens | MMQ in place | MMQ gathered | W4A16 |
| --- | --- | --- | --- |
| 1024 | 1034 / 49.8 | 1415 / 36.4 | 1110 / 46.4 |
| 2048 | 1314 / 78.4 | 1824 / 56.5 | 1265 / 81.5 |
| 4096 | 2175 / 94.8 | 2819 / 73.1 | 1629 / 126.6 |
| 8192 | 3667 / 112.5 | 4325 / 95.3 | 2714 / 151.9 |
| 16384 | 6570 / 125.5 | 7269 / 113.4 | 4722 / 174.6 |

- In the kernels at 16,384 tokens: gate/up 198 TFLOP/s, down 165 TFLOP/s. Writing the FP32 `Dm` rows is about 15% of
  the down kernel.
- With 16 experts for each launch the layer takes 5654 µs at 16,384 tokens: the grid is then only 2.5 times the SM
  count. Keep the launches large.
- Relative RMS error of a layer's output against a double-precision reference (exact weights, FP32 activations):
  W4A16 1.7e-3 (f16 input) and 2.9e-3 (bf16 input), MMQ 1.2e-2, FP4 batch (W4A4) 1.6e-1.

**Engine** (`basalt-bench`, `--kv int8 --max-context 262144 --ple-io ram`, route off and on in turns, 6 runs each,
tokens/s, mean ± standard deviation):

| Prompt | Off (MMQ) | On | Change |
| --- | --- | --- | --- |
| 16k | 11143 ± 3552 | 11162 ± 3108 | +0.2% |
| 32k | 14332 ± 456 | 16752 ± 442 | +16.9% |
| 64k | 14553 ± 169 | 16964 ± 777 | +16.6% |
| 128k | 15342 ± 174 | 18013 ± 788 | +17.4% |

- The 16k prompt is two chunks of about 8,300 tokens. These are below the streamed walk's size on this machine
  (9,216 tokens), so they keep MMQ in place. Its large spread comes from the cache slots that the read borrows.
- The desktop used about 800 MiB of VRAM in these runs, more than in the README's runs. Compare only within the table.
- Power reaches about 490 W of the 500 W limit with the route on (about 460 W off).

**Numerics.** The route changes the bits of a prompt read: the activations are no longer rounded to q8_1. Check on
real text: 12,288 wikitext tokens through the prompt path, then 4,383 positions scored through the decode path.

| Pair | KLD mean | Same top-1 | Target log-probability |
| --- | --- | --- | --- |
| MMQ, two runs | 0 | 100% | equal bits |
| W4A16, two runs | 0 | 100% | equal bits |
| MMQ and W4A16 | 0.0224 | 94.2% | -1.3083 and -1.3104 (difference -0.0021 ± 0.0038) |
| decode-path prompt and MMQ | 0.0245 | 93.8% | -1.3049 and -1.3083 |
| decode-path prompt and W4A16 | 0.0240 | 93.9% | -1.3049 and -1.3104 |

The two routes are equally near to the decode path's reading of the same prompt. With the route off, the scores have
the same bits as before this change.

**Tests.** `fp4a_expert_test` (`fp4_expert_bench --check`): both input types against the double reference, and the
same bits in batches of 128 and of 16 experts. With it, `ada_e2m1_round_test`, `fp4_route_test`,
`prefill_mmq_nvfp4_test`, `narrow_bf16_parity`, `moe_fp4_tma_test`, `prefill_fp4_test` and `moe_mmq_ada_test` pass.

**Open**

- Chunks below the streamed walk's size keep MMQ. A flat walk for resident-only layers was tried and gave 0 to 7% on
  8,300-token chunks. It is not in the code.
- The dequantization and the loads still stop the tensor cores for part of each k-tile (the kernels are at 47 to 57%
  of the MMA peak). Producer warps could overlap them with the MMAs.
- bf16 `Dm` rows could remove most of the down kernel's write time. The combine must then read bf16.
- Not measured: half-rate cards with `BASALT_ADA_FP4A=1`, and a 600 W power limit.

## Deviations from the contract

1. The Ada FP4 GEMM is kept as sm_89 bodies of `gemm_kernel` / `batch_gemm_kernel` but not routed for qwen4exp.
   - The contract says to keep it only if it beats MMQ. It does not, so the qwen4exp route stays MMQ.
   - I kept the bodies, rather than traps, because they are correct and tested, and they give `fp4::run` /
     `fp4::run_batch` a working sm_89 implementation instead of a refusal.
   - As a result the FP4 tests (`prefill_fp4_test`, `moe_fp4_tma_test`) run and pass on the Ada GEMM; they do not
     skip.
   - If the lead prefers traps, revert the `ada_ktile` part of commit 4541b06 and make those two tests skip.
2. `prefill_fp4_test` on Ada: the down check against the double H's rounding allows RMS 2.5e-4 instead of 1e-4.
   - The kernel's own error is what the new check measures: 6.7e-8 RMS against the rounding of the GPU's H.
   - The 1.46e-4 comes from H values on E2M1 rounding boundaries taking the neighbouring code. The f16-MMA gate/up
     sums in another FP32 order than the FP4 MMA. Its gate/up RMS is still 2.8e-7 against the 1e-5 tolerance.
3. `moe_fp4_tma_test` on Ada checks FP32 down rows; the BF16 `dm16` output is not checked. `run_batch` writes `dm16`
   only on the TMA path, which sm_89 lacks.
4. Numerics vs Blackwell: for chunks of 1,024 tokens or more, Blackwell runs W4A4 and Ada runs MMQ W4A8. This is not a
   loss of precision, but logits will not match a Blackwell run bit for bit at those chunk sizes. Greedy identity with
   drafting on and off is unaffected, because the prompt path is the same in both cases.
5. Includes: `basalt/core/cuda_cc.hpp` is now included in `moe_fp4.cu`, `fp4_dense.cu` and `layout.hpp`. This was
   needed for the macros. The Blackwell preprocessing changes only by that header's declarations (section "Blackwell
   unchanged").

## Known gaps and open problems

- `window_gemm_parity`, `qsa_prompt_attn_parity` and `fp4_dense_tma_test` passed (or skipped) only through local
  links. Their ctest targets need the other workstreams' sm_89 fixes in `kernels` / `model_qwen4exp_kernels`.
- The two-term (TWO) FLAT products used by Gemma 4, Inkling and dense packs run the Ada `ada_ktile<.., 2>` path and the
  128-row kernel on sm_89. That path is compiled but untested; those models are non-goals.
- NaN input to the software E2M1 rounding gives code 7 with the input's sign. I could not check this against the
  hardware instruction, because there is no sm_120 card here. The quantizers never feed NaN from finite activations.
- The sm_89 build prints `#177-D declared but never referenced` warnings for the trapped kernels' helpers in
  `moe_fp4.cu` and `fp4_dense.cu`.
- `fp4_expert_bench` uses a uniform routing. Real routings are skewed, which favours neither route in particular. The
  engine-level prompt throughput was not measured: the contract does not allow running the engine.
