# Ada port, test suite status (sm_89, RTX 4090)

Branch `worktree-agent-a363ce4fd2e5d8bf3`, based on `ada-sm89` (ef4c951). Build `build-ws`: `-DBASALT_MODELS=qwen4exp
-DCMAKE_CUDA_ARCHITECTURES=89 -DBUILD_TESTING=ON`, Release, ccache (CONTRACT.md section 7). The full `ctest` of the
merged build (`build-ada`, 289 / 307 passed) had 18 failures; this file says what was done for each and its result.

Every source change is additive behind `BASALT_ADA` (or an Ada-only cmake file). Checked with `nvcc -E` for
`BASALT_CUDA_CC=120`, `compute_120a`: `src/models/qwen4exp/prefill/gemm.cu` preprocesses to the base commit's code plus
`cuda_cc.hpp`'s declarations, `src/kernels/cuda/moe_tile.cu` to the same lines as before (the header was already
included). The comment rewording (item 7) changes comments only. In the tests, the Blackwell branches keep their text;
`gpu_select_test` spells the major capability of its own cards `kOursMajor` (12 on Blackwell, as before).

## Summary

ctest summary line (full suite, `ctest --test-dir build-ws`, run serially): see "Full run" at the end.

| # | test | what was done | result |
| --- | --- | --- | --- |
| 1 | `native_grouped_parity` | skip the NVFP4 / MXFP8 2304 x 1152 own-order cases on sm_89 (printed) | passed |
| 1 | `moe_ffn_parity` | skip the tile gate_up / down section on sm_89 (printed); `gate_up_tile` / `down_tile` refuse on sm_89 | passed |
| 2 | `dec_moe_parity_nvfp4` | skip the `dec_moe_vram` cases on sm_89 (printed) | passed |
| 2 | `dec_moe_parity_a3b` | same | passed |
| 2 | `dec_moe_parity_a3b_kq` | same | passed |
| 3 | `gqa_attn_parity` | frozen hashes printed, not gated on sm_89; device-table path vs host-table path gated | passed |
| 3 | `gqa_window_parity` | frozen hash printed, not gated on sm_89 | passed |
| 4 | `fp8_gemm_test` | exit 77 on sm_89 with the reason | skipped |
| 4 | `moe_mxfp8_test` | exit 77 on sm_89 with the reason | skipped |
| 4 | `bf16_chunk_test` | the FP8 / FP4 product and gating-projection parts skipped (printed), the rest runs | passed |
| 5 | `pdl_order` | disabled in Ada builds (`cmake/ada/integration.cmake`) | not run (disabled) |
| 6 | `gpu_select_test` | own fake cards take the build's capability; Ada cases with an sm_120 card as the foreign one | passed |
| 7 | `model_layering` | the port's comments in shared kernels no longer name models | passed |
| 8 | `hc8_parity` | fixed in the engine: width-independent BF16 / FP16 prompt products on sm_89 | passed |
| 8 | `prefill_hc_up_mix_test` | same fix | passed |
| 8 | `prefill_width_test` | same fix | passed |
| 9 | `loader_test` | fails identically at the pre-port base 03718b9 (sm_120 build): not the port | failed (pre-existing) |
| 9 | `path_utf8_test` | fails identically at the pre-port base 03718b9 (sm_120 build): not the port | failed (pre-existing) |

## Item by item

### 1. `native_grouped_parity`, `moe_ffn_parity`: the expert tile kernels

- `moe_ffn_parity` trapped in `moe::gate_up_tile` (`xt::gate_up_tma`, TMA + mbarrier, `__trap()` below sm_90). Its
  tile section (accuracy against double, window invariance, microbench) is now under `#if !BASALT_ADA`; on sm_89 it
  prints `tile gate_up and down: SKIPPED on sm_89 (...)`. The router, top_k, combine, group and window-invariance checks
  and the router / top_k microbench still run and pass.
- `native_grouped_parity` never calls the tile entry points: its trap was `check_invariant(40|46, 2304, 1152)`, which
  `native_expert_grouped` sends to the persistent stream kernels (`native_gu_stream_kernel` /
  `native_down_stream_kernel` on `nvfp4_grouped_mma.cuh`: TMA + block-scaled MMA, `__trap()` below sm_90). Those six
  cases are skipped on sm_89 with a printed line; every other case (all format pairs at 512 x 256, 2560 x 640,
  5120 x 2304, NVFP4 512 x 256 and 2560 x 640) runs and is bitwise equal to v1. `native_grouped_parity_glue` was
  already passing and is unchanged. Note: `native_expert_grouped` itself still launches the trapping stream kernels for
  NVFP4 / MXFP8 at 2304 x 1152 on sm_89 (no host refusal was added there); no qwen4exp shape has those widths.
- `src/kernels/cuda/moe_tile.cu`: `gate_up_tile` and `down_tile` log `moe gate_up_tile: the tile expert kernels need
  TMA (sm_90+), not available on sm_89` (resp. `down_tile`) and exit(1) on an Ada build, instead of launching a kernel
  that traps. The engine does not reach them on Ada (ef4c951 keeps `all_resident_` false, so `record_moe.cpp`'s
  `ar_on()` tile branch is not taken).

### 2. `dec_moe_parity_nvfp4`, `_a3b`, `_a3b_kq`: `dec_moe_vram`

The "fused VRAM" check and the "VRAM kind 1..3" checks are under `#if !BASALT_ADA`; on sm_89 each window prints
`fused VRAM and VRAM kinds 1..3 T=n: SKIPPED on sm_89 (dec_moe_vram is not used by an Ada build)`. The engine never
calls `dec_moe_vram` on Ada (`decode/verify/expert_resources.cpp` sets `d->vram = -1`). Every other case (route, split
route, tail, combine variants, glue plan / rows / ring variants, peers, peer math) runs and is bitwise equal. The skip
covers every format, so `dec_moe_parity_kq` (which passed before: its K-quant pairs fit the non-TMA pair kernel on
sm_89) no longer runs its VRAM cases either; `dec_moe_vram` refused the NVFP4 pair (40 / 40) and the 12 / 13 K-quant
pair of `--a3b-kq` on sm_89 (`dm_vram_blocks` finds no resident block of the cooperative kernel).

### 3. `gqa_attn_parity`, `gqa_window_parity`: frozen hashes

The frozen hashes are the sm_120 kernels' bits. On sm_89 the comparison is printed (`DIFFERENT`, with
`(sm_89: the frozen hashes are sm_120's; not gated)`) and does not fail the test. Every reference and bitwise check
still gates. `gqa_attn_parity` folded the device-table path's bits into the frozen comparison only; on sm_89 that path is
now gated against the host-table path's hash directly (`hash_dev == hash[3]`: bitwise equal on the 4090).

### 4. `fp8_gemm_test`, `moe_mxfp8_test`, `bf16_chunk_test`

- `fp8_gemm_test`, `moe_mxfp8_test`: print the reason and exit 77 on sm_89 (both already had `SKIP_RETURN_CODE 77`).
- `bf16_chunk_test`: three parts reach products that refuse sm_89 and are skipped there with a printed line:
  `fp8::gemm` (StoreBf16 / AddBf16), `fp4_dense::product*` (sm_120 FP4 tensor cores) and `gdn_gating_proj` (thread-block
  clusters). Everything else runs and passes: fp8 / fp4 `rms_norm_quantize` on BF16 rows, `gdn_recurrence_bf16`
  (history, state, scales, BF16 out), `attn_qk_prepare_bf16`, `gqa_prompt_attn_bf16`, `attn_gate_e4m3`,
  `attn_gate_bf16`.

### 5. `pdl_order`

New `cmake/ada/integration.cmake` (added to the Ada `foreach` at the end of `CMakeLists.txt`) sets `DISABLED` on
`pdl_order` with a configure-time message: sm_89 has no `griddepcontrol` (`pdl.hpp` compiles the wait and trigger out
below sm_90, PDL launch is gated to 9.0+), so the SASS holds no ACQBULK to audit. ctest lists it as "Not Run
(Disabled)". `tools/check_pdl_order.py` is unchanged.

### 6. `gpu_select_test`

Parameterised: the fake cards that stand for this build's cards are `card(..., kOursMajor, kOursMinor, ...)`
(`kCudaCCMajor` / `kCudaCCMinor`; on Blackwell exactly the 12.x cards as before). The three sections that use an sm_89
card as the one a Blackwell build cannot run (the sm_89 main-card / split / PEER_ADA rules, and "a first card Basalt
cannot run") stay for Blackwell builds; an Ada build checks the same rules with an sm_120 card as the foreign one (main
card refused, split / tensor refused, peer refused, not offered in the "unused" warning). The `check_gpu_modes` case with
an sm_89 peer passes unchanged in both builds. `src/program/gpu_select.cpp` is unchanged.

### 7. `model_layering`

Comments only: `src/kernels/cuda/dense_ops.cu` (two), `src/prefill/fp8_gemm.cu`, `src/prefill/moe_mxfp8.cu`,
`src/prefill/q8_gemm.cu` say "no model an Ada build serves ..." instead of naming models. The new comment in
`moe_tile.cu` follows the same rule. `tools/check_model_layering.sh` passes.

### 8. `hc8_parity`, `prefill_hc_up_mix_test`, `prefill_width_test`: BF16 / FP16 prompt products

Cause: on sm_89 cuBLASLt offers no split-K 1 algorithm for several shapes (FP16 2560 x 6144 at 512 rows: 8 candidates,
split-K 2..8; BF16 320 x 10240: split-K 3..32), so `Gemm::product` fell back to `cublasGemmEx` at every width and a
row's bits moved with the chunk width (`prefill_width_test`, `hc8_parity` "row slices"). And no sm_89 cuBLAS kernel sums
a row as the single m16n8k16 chain over k from zero that `gr_up_mix` (the fused hc up + mix, used from 33 rows) runs, so
`prefill_hc_up_mix_test`'s fused vs two-step comparison differed (tens of percent of outputs) - which in the engine
would make an hc up row's bits differ between chunks under and over 33 rows.

Which products of the published pack (hc_fp8 + dense_i8 + head_i8 + NVFP4 experts) reach `Gemm::bf16` / `f16` on Ada:
the dense projections are int8 (`i8_multi`), the hc down / up are the FP8 forms (`fp8_a8_gemm_f32`, `gr_up_mix_f8`),
experts take MMQ. What remains: the router and the GDN alpha / beta (`bf16_multi`, N <= 256: the thin kernel), the
shared-expert gate (N = 1: thin), and the MTP drafter's K/V prefill (`prefill/draft_kv.cpp`): its hc down
(N = LR = 256 on A3B: thin) and its hc up through `up_mix` (N = 8192, K = 256), which ran `gr_up_mix` from 33 rows and
cuBLAS + `gr_mix_r` below. So on the published pack the width dependence reached the drafter's K/V rows (the draft
proposals, never the verified output), and any BF16 / hc8 pack form on Ada.

Fix (`src/models/qwen4exp/prefill/gemm.cu`, behind `BASALT_ADA`):
- `Gemm::product` runs every BF16 / FP16 product whose operands the thin kernel takes (K a multiple of 64, 16-byte
  aligned rows, beta 0 or 1) on the thin kernel, whatever N (`thin_fits_any_n`; the Blackwell bound N <= 256 stays in
  the `#else`). Its sum order depends on K alone (one m16n8k16 chain over k from zero), so a row is the same at every
  width and equals `gr_up_mix`'s bits.
- `pinned()` (the cuBLASLt route, for products the thin kernel cannot take) walks up to 64 heuristic candidates for a
  split-K 1 algorithm valid at every probed width, then sets split-K to 1 (no reduction scheme) on the offered ones and
  takes the first valid at every probed width. With this alone (before the thin route), `prefill_width_test` passed
  bitwise; `prefill_hc_up_mix_test` did not, hence the thin route.

Results: all three pass with no test change and no tolerance touched (`prefill_hc_up_mix_test`: 0 outputs differ at
every T from 33 to 27,798 for BF16 and the 8-bit copy, hashes equal; `prefill_width_test`: every row matches the
512-row run bit for bit, FP16 and BF16; `hc8_parity: ok`).

Cost: the thin kernel (64 x 32 tiles, three cp.async stages, four warps) is slower than cuBLAS on large products. On the
published pack only the drafter's hc up under 33 rows and products that were already thin take it; a BF16 or hc8 pack
form on Ada would see slower prompt products. Not benchmarked here.

### 9. `loader_test`, `path_utf8_test`

Built at the pre-port base 03718b9 (`git archive` into a scratch tree, same toolchain, `-DCMAKE_CUDA_ARCHITECTURES=120`,
targets `loader_test path_utf8_test` only) and run on this machine: both fail exactly as in the Ada build.
- `loader_test`: `FAIL cards first: the card's bytes land first, then the bar reads ram`.
- `path_utf8_test`: `set_working_dir took the UTF-8 path -> FAILED`. Likely cause: `platform::absolute_path(".")`
  returns `std::filesystem::absolute(".")`, which libstdc++ spells `<cwd>/.` (checked: `/tmp/.`), so it never compares
  equal to the directory the test changed into.
The port touches neither test nor the code under them; not fixed here.

## Files changed

- `CMakeLists.txt`: `integration` added to the Ada `foreach`.
- `cmake/ada/integration.cmake` (new, Ada builds only).
- `src/kernels/cuda/moe_tile.cu`, `src/models/qwen4exp/prefill/gemm.cu`: Ada branches (above).
- `src/kernels/cuda/dense_ops.cu`, `src/prefill/fp8_gemm.cu`, `src/prefill/moe_mxfp8.cu`, `src/prefill/q8_gemm.cu`:
  comments.
- Tests: `tests/kernels/moe_ffn_parity.cpp`, `tests/models/qwen4exp/kernels/native_grouped_parity.cpp`,
  `tests/models/qwen4exp/kernels/dec_moe_parity.cpp`, `tests/kernels/gqa_attn_parity.cpp`,
  `tests/kernels/gqa_window_parity.cpp`, `tests/kernels/fp8_gemm_test.cpp`, `tests/kernels/moe_mxfp8_test.cpp`,
  `tests/kernels/bf16_chunk_test.cpp`, `tests/program/gpu_select_test.cpp`.

## Full run

`ctest` in `build-ws` (all 307 tests, serially, 1,488 s, GPU shared):

```
99% tests passed, 2 tests failed out of 306
```

- 306 counted: `pdl_order` is disabled and not counted. Of the 304 that ctest counts as passed, 15 are skips: the 13
  skipped before this work (two-GPU, mid-chain, `hc_fused_parity`, `q8_gemm_test`, `fp4_dense_tma_test`, ...) plus
  `fp8_gemm_test` and `moe_mxfp8_test`. 289 ran and passed.
- Failed: `path_utf8_test` and `loader_test`. Both fail the same way at the pre-port base (item 9), so the port did not
  cause them.
- Before this work: `94% tests passed, 18 tests failed out of 307`.
