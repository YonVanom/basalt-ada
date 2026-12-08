# Ada port — workstreams

Read `CONTRACT.md` first: it binds every workstream. This file gives each workstream its scope (the files it owns), the
interfaces it must keep, what it must deliver and the tests that accept it. File:line references are from a survey of
commit `f81ae6d` and may drift by a few lines.

Facts every workstream should know:

- The published pack (`Qwen4-35B-A3B-NVFP4.basalt`) has: hyper-connection matrices only as `hc_fp8` (E4M3 rows, one
  BF16/UE8M0 scale each - no other copy), dense projections as int8 rows (`kNativeI8Row`), the head as int8 rows
  (`head_i8`), routed experts NVFP4, the n-gram table IQ4_NL, MTP and DFlash 2 drafters (DFlash 2 matrices Q8_0 + BF16).
- On the target the routed experts are partly in the RAM tier, so the decode expert path is `dec_moe_glue` +
  `native_expert_grouped` (dp4a NVFP4, already sm_89-safe); the tile experts (`expert_tile.cuh`) are off.
- `cuda_cc_is_ours()` accepts 8.9 in an Ada build, so host checks written as "is this our card" pass on the 4090. Some
  of them then enable sm_90 kernels. Every such gate must be made false on Ada where the kernel has no Ada body.
- `launch_pdl` is already safe on sm_89 (plain launch). Hand-made launches that set the programmatic-dependency
  attribute without a device check exist in `native_moe.cu:270-290`, `gu2.cuh:493-500`, `fp8_tma/common.cuh:342-350`.
- `include/basalt/kernels/ada_cvt.cuh` (done, tested) has the software E2M1 decode and the bf16x2 multiply;
  `fp4_cvt.cuh` and `narrow_bf16.cuh` already route to it on sm_89.
- Shape constants: `src/models/qwen4exp/meta.hpp` (`kA3b`: hidden 2048, 40 layers: 30 GDN + 10 QSA, 4 hyper-connection
  streams, 256 experts top-8 + 1 shared).

CMake: each workstream registers its new tests and Ada-only build rules in its own file `cmake/ada/<ws>.cmake` (already
included from the end of `CMakeLists.txt` in Ada builds). Do not edit other CMake files except where your section says so.

---

## WS-FP8: block-scaled FP8 (hyper-connections, FP8 GEMMs)

**Why:** every decode step reads the hyper-connections through `hc_fp8_mix_read`, which needs block-scaled FP8 MMA
(`kind::mxf8f6f4 ... ue8m0`) and TMA. There is no other copy of these matrices and no fallback: without this
workstream the model cannot run at all. The prompt path's hyper-connection down product (`fp8_a8_gemm_f32`) and the MTP
drafter's reads use the same machinery.

**Owns:**
- `src/models/qwen4exp/kernels/hc_fp8_mix.cu`, `hc_fp8_mix_internal.hpp`
- `include/basalt/kernels/fp8_tma/*` (`common.cuh`, `fp8_gemm.cuh`, ...)
- `src/kernels/cuda/fp8_gemm.cu`
- `src/models/qwen4exp/kernels/hc_fused.cu`, `hc_fused_a3b.cu`, `hc8_gr.cu`
- `src/prefill/fp8_gemm.cu`, `src/prefill/moe_mxfp8.cu` (compile-only, see below)
- tests: `tests/kernels/fp8_a8_gemm_test.cu`, and the hc parity tests' sources (`hc_fp8_mix_parity`,
  `hc_fp8_mix_ref_parity`, `hc_fused_parity`, `hc8_parity`, `prefill_hc_up_mix_test`) - additive Ada branches only
- `cmake/ada/fp8.cmake`

**Deliver:**
1. Ada bodies for every kernel `hc_fp8_mix_read` and `hc_fp8_mix_has`'s users launch (`combine_stream_encode`,
   `down_small`, `finish_small_down`, `grouped_up_kernel`, `combine_stream_down`, ... see `hc_fp8_mix.cu`), using
   `mma.sync m16n8k32 e4m3` with the UE8M0 block scales applied per 32-wide k block to FP32 partials, `cp.async`
   loaders instead of TMA, no mbarrier transaction counts. Same outputs, same buffers, same stream.
2. An Ada body for `fp8_a8_gemm_f32` (`src/kernels/cuda/fp8_gemm.cu` -> `fp8_tma/fp8_gemm.cuh`), used by the prompt's
   hc down product (`prefill/layer.cpp:94`).
3. `hc_fused.cu`, `hc_fused_a3b.cu`, `hc8_gr.cu` compile on sm_89 with their TMA / cluster kernels behind
   `BASALT_ADA_DEVICE` (`__trap()` body), and their host gates false on Ada: `hc_fused_supported()` (hc_fused.cu ~1681,
   1912 - today it passes on a 4090 because 98 KiB + 1 KiB equals the opt-in limit), and `hc8_gr`'s cluster path. Then
   `dec_hc` is off and the reads take the existing `fused_gr` / `hc_fp8_mix_read` routes.
4. Hand-made PDL launch in `fp8_tma/common.cuh:342-350`: do not set the attribute on Ada.
5. `src/prefill/fp8_gemm.cu`, `src/prefill/moe_mxfp8.cu` (used only by Gemma 4 / Inkling, not by qwen4exp): compile on
   sm_89 with `__trap()` bodies behind `BASALT_ADA_DEVICE`, and their host entry points fail cleanly on Ada (return the
   library's error value or throw with a message naming sm_89) - never launch a trap.

**Accept:** `hc_fp8_mix_ref_parity` (against the CPU reference; today it skips unless major == 12 - make it run on 8.9),
`hc_fp8_mix_parity`, `hc8_parity`, `hc_fused_parity` (passes, or skips with code 77 and a message on Ada because the
fused path is off there), `fp8_a8_gemm_test` and `prefill_hc_up_mix_test` pass on the 4090. Shapes: hc at A3B width
(hidden 2048, 4 streams) for T = 1..8 and the batch windows, and prompt chunks up to 4096 tokens with odd tails.

---

## WS-I8: int8 GEMMs and the dense decode chain

**Why:** every prompt chunk's dense projections (GDN qkv/z/out, QSA q/k/v/o, shared expert, router) run
`i8::gemm_segmented`, whose `gemm_kernel` (TMA) runs for T > 8 columns; the int8 head (`w8a8_head`) uses the same
code for windows over 8 columns. `mid_chain`'s fused kernel `k_mid` would silently do nothing on sm_89.

**Owns:**
- `src/prefill/i8_gemm.cu`, `include/basalt/prefill/i8_gemm.hpp` (no interface change)
- `src/models/qwen4exp/kernels/dense_tc.cu`, `dense_sk.cu`, `dense_w8a8.cu`, `mid_chain.cu`, `attn_chain_kernel.cuh`,
  `attn_chain_bound.cuh`, `qsa_mid.cu`
- `src/kernels/cuda/dense_ops.cu`, `src/prefill/q8_gemm.cu` (compile-only, see below)
- `src/models/qwen4exp/kernels/native_moe.cu`, `src/**/gu2.cuh` (the hand-made PDL launches only)
- tests: `i8_gemm_epilogue_test`, `dense_tc_parity`, `mid_chain_parity*`, `qsa_mid_parity`, `q8_gemm_test`,
  `dense_ops_parity` sources - additive Ada branches only
- `cmake/ada/i8.cmake`

**Deliver:**
1. An Ada body for `i8::gemm_segmented`'s `gemm_kernel` (i8_gemm.cu ~154): `mma.sync m16n8k32 s8` (exists on sm_89),
   `cp.async` multi-stage loaders, the same epilogues (every epilogue variant the file has), the same segment semantics.
   Results must be bitwise equal to the Blackwell kernel's where the math is integer (the int32 accumulators) and equal
   to the existing epilogue's float math otherwise.
2. `mid_chain_init()` returns "not available" on Ada (`mid_chain.cu` ~656), so `record_layer.cpp:265` falls back to
   `dense_proj`; `k_mid` gets an explicit `__trap()` body on Ada so a missed gate fails loudly.
3. `dense_tc`: on Ada never launch a TMA kernel. int8 rows already go to `dense_sk` (sm_80-safe); for the other packs'
   formats (Q6_K / Q8_0) use the existing `native_mmvq` fallback (`projection.cpp:30-32`) by making `dense_tc_mask()`
   (dense_tc.cu ~1677, hard-coded 29) exclude the TMA paths on Ada. Explicit `__trap()` in the TMA kernels' Ada bodies.
4. `qsa_mid` (`qsa_qproj_half`, N == 2560 only, not A3B): make sure it can never be launched on Ada; trap body.
5. Hand-made PDL launches in `native_moe.cu:270-290` (`dec_moe_combine`) and `gu2.cuh:493-500`: no PDL attribute on Ada.
6. `dense_ops.cu` (its cluster kernel `gdn_gating_proj` ~402 is used only by `src/dense/forward.cpp`) and
   `src/prefill/q8_gemm.cu` (Inkling only): compile on sm_89 with `__trap()` bodies behind `BASALT_ADA_DEVICE`, host
   entry points fail cleanly on Ada. The rest of `dense_ops.cu` (used by DFlash 2: `norm_pack`, `dyn_conv2_*`,
   `attn_qk_prepare*`, `swiglu_bf16`, `candidate_path*`) must keep working.

**Accept:** `i8_gemm_epilogue_test` passes on the 4090 for T = 1..8 (gemv) and T = 9..4096 (the Ada gemm) with odd
tails and every epilogue; `dense_tc_parity` runs its int8-row (dense_sk) cases on 8.9 and passes (it skips below 9
today); `mid_chain_parity*` and `qsa_mid_parity` skip with 77 on Ada; `dense_ops_parity` passes for the DFlash 2 ops.
Add a test that the head (`w8a8_head`) gives the same logits for a window of 12 columns through the Ada gemm as
column-by-column through the gemv.

---

## WS-GDN: gated delta-net recurrence

**Why:** the solo verify window with `pair_ok` runs `dec_gdn_rec` (cluster kernels `rec_kernel` / `rec_tree32_kernel`,
gdn_window.cu ~494/500), and prompt reading runs `gdn_chunk_kernel` (gdn_prompt.cu ~473, mbarrier try_wait.parity),
which has no alternative. `verify_kernels.cu` does not compile because of one `cp.async.bulk.prefetch`.

**Owns:**
- `src/kernels/cuda/gdn_window.cu`, `include/basalt/kernels/gdn_window.hpp` (no interface change)
- `src/kernels/cuda/gdn_prompt.cu`, `include/basalt/kernels/gdn_prompt.hpp` (no interface change)
- `src/models/qwen4exp/kernels/verify_kernels.cu` (the prefetch at ~481 in `gdn_commit_lazy_kernel` only)
- `src/models/qwen4exp/decode/verify/record_gdn.cpp` (routing only, additive `BASALT_ADA` branches)
- tests: `dec_gdn_parity`, `gdn_seg_split_parity`, `gdn_chunk_parity` sources - additive Ada branches only
- `cmake/ada/gdn.cmake`

**Deliver:**
1. Decode: on Ada the solo `pair_ok` window uses the existing split kernels (`dec_gdn_rec_split` +
   `dec_gdn_rec_norm`, as `record_gdn.cpp:166-175` already does when `!pair_ok`), or an Ada body of `dec_gdn_rec`
   without clusters if it is faster - your choice, measured. The cluster kernels get `__trap()` Ada bodies and are
   never launched. Keep the result bitwise identical between a window's rows and a T=1 step where the Blackwell path
   guarantees it (CONTRACT section 5: greedy identity with drafting on and off).
2. Prompt: an Ada body for `gdn_chunk_kernel` (and anything else in gdn_prompt.cu that does not compile) with
   `cp.async` / `__syncthreads` instead of mbarrier phases; same chunked algorithm, same outputs and state layout.
3. `verify_kernels.cu`: the prefetch becomes `prefetch.global.L2` (or nothing) on Ada.

**Accept:** `dec_gdn_parity` runs on 8.9 (today it skips below 9) and passes for the split path against its reference;
`gdn_seg_split_parity` passes on 8.9 against a non-cluster reference (the CPU/scalar reference, not the split kernel
itself); `gdn_chunk_parity` passes for chunk lengths 1..4096 with odd tails; a new test shows a T-row window and T
one-row steps give the same recurrent state and outputs bit for bit.

---

## WS-FP4: prompt experts, prompt attention, DFlash 2 window GEMMs

**Why:** prompt chunks of 1,024 tokens or more run NVFP4 experts on FP4 tensor cores (`moe_fp4.cu`, `kind::mxf4nvf4`
+ TMA). Chunks below 1,024 tokens already use the dp4a MMQ path (`mmq_nvfp4`, sm_89-safe). DFlash 2's GEMMs
(`window_gemm*.cu`) and the prompt attention (`qsa_prompt_attn`) used Blackwell conversions that `ada_cvt.cuh` now
replaces, except `mul.rn.bf16x2` used directly in `window_gemm.cuh`.

**Owns:**
- `src/prefill/moe_fp4.cu`, `include/basalt/prefill/moe_fp4.hpp` (no interface change),
  `src/models/qwen4exp/prefill/layout.hpp` / `experts.hpp` / `expert_fp4.cpp` (routing only, additive)
- `src/prefill/fp4_dense.cu` (compile-only)
- `src/kernels/cuda/window_gemm.cuh`, `window_gemm*.cu`
- `src/models/qwen4exp/kernels/qsa_prompt_attn.cu`, `qsa_prompt_attn_body.inc`
- tests: `prefill_fp4_test`, `moe_fp4_tma_test`, `fp4_dense_tma_test`, `prefill_mmq_nvfp4_test`,
  `window_gemm_parity`, `qsa_prompt_attn_parity`, `narrow_bf16_parity` sources - additive Ada branches only
- `cmake/ada/fp4.cmake`

**Deliver:**
1. Correctness first: on Ada every prompt chunk's NVFP4 experts go through MMQ (`FP4_MIN_TOKENS` behaves as infinite on
   Ada, `prefill/layout.hpp:62`), and `moe_fp4.cu` compiles with `__trap()` Ada bodies for the FP4 tensor-core / TMA
   kernels, whose host entry points are never reached on Ada.
2. Then performance, only if it pays: an Ada NVFP4 expert GEMM for large chunks (E2M1 x UE4M3 dequantized to FP16 in
   registers or shared memory, `mma.sync m16n8k16 f16` with FP32 accumulate, activations as FP16 - or E4M3 activations
   with `m16n8k32 e4m3` if the Blackwell path already rounds activations to FP4/FP8; check what it does and do not go
   below its precision). Keep it only if a microbenchmark at 1,024 / 2,048 / 4,096 tokens per chunk beats MMQ on the
   4090; report both numbers either way.
3. `window_gemm.cuh`: `mul.rn.bf16x2` -> `ada::mul_bf16x2` on Ada; `window_gemm_f8.cu` and `window_gemm_nvfp4.cu`
   compile and pass. Fix `tests/kernels/narrow_bf16_parity.cu` the same way.
4. `qsa_prompt_attn`: confirm the int8-KV path (what `--kv int8` uses) and the NVFP4-KV path pass on 8.9.
5. `fp4_dense.cu` (Gemma 4 / Inkling / dense only): compile with `__trap()` Ada bodies, host entry points fail cleanly.

**Accept:** `prefill_mmq_nvfp4_test`, `window_gemm_parity` (Q8_0 and NVFP4_PLANES formats), `qsa_prompt_attn_parity`
and `narrow_bf16_parity` pass on the 4090; the FP4 tests pass on the Ada GEMM if one is kept, else skip with 77 and a
message; a test or log shows a 1,536-token chunk taking the MMQ route on Ada.
