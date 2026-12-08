# WS-MOE status: the prompt's expert path on the 4090 (Ada, sm_89)

Branch `worktree-agent-aeb93d2b065f5da7c`, based on `ada-sm89` at 1610a31. Built with the contract's configure command
(ccache launchers, `-j 4`) and tested on the RTX 4090.

## Result in one paragraph

One qwen4exp expert layer as `expert_mmq.cpp` runs it on sm_89 (q8_1 activations, 16 gate/up products, SwiGLU, H to
q8_1, 16 down products) is **13% / 10% / 14% faster at 1k / 4k / 16k tokens a chunk**, with every output bit unchanged.
Three changes:
- `mul_mat_q_ada`, a pipelined form of llama.cpp's MMQ kernel for NVFP4, runs the gate/up products.
- The activations are quantized once a token and read through the routed rows' token table, not quantized once a
  routed row.
- SwiGLU is quantized in the same pass, so H is never written.

The MMQ dot itself is not faster. On this card it is bound by its own per-16-scale float epilogue: measured, that
pattern alone tops out at about 300-350 of the int8 tensor cores' 678 TOPS, even with every operand already in
registers. Two redesigns of the kernel's tiling did not beat llama.cpp's. The old path stays selectable
(`BASALT_ADA_MMQ=0`), and a Blackwell build preprocesses every changed file to the text it had before.

## Where MMQ's time goes on sm_89 (the analysis)

### What runs

- **Config.** `mul_mat_q<GGML_TYPE_NVFP4, J, false>` uses llama.cpp's *Ampere* tile table (`mmq_config.cuh`, from
  `mmq-config-ampere.cuh`):
  - 256 threads (8 warps), 128 weight rows a tile, "occupancy 1", stream-k on.
  - J is the narrowest of 8, 16, 24, 32, 40, 48, 64, 80, 96, 112, 128 that covers the group's largest expert in the
    fewest tiles. Profiles show J = 40/48 at 1k tokens, 80 at 4k, 112/128 at 16k and in the engine's 26k profile.
- **Resources.**
  - 254 registers at J = 128 (236 at 112, 198 at 64, 140 at 48).
  - 62 KB of dynamic shared memory at J = 128: 43 KB weight tile, 18.4 KB activation tile.
  - **One block, 8 warps, an SM.** The 254 registers limit it, and two 62 KB blocks would not fit 100 KB either. On an
    A100 (164 KB) the table's occupancy target would at least be possible; here nothing can overlap a block's loads.
  - No static `__shared__`: no alignment problem of the phase-2 kind. The tiles' row strides keep ldmatrix's 16-byte
    rows on distinct banks.
- **Stream-k.**
  - A full qwen4exp group (16 experts) has 128·ntx (gate/up) or 256·ntx (down) tiles, a multiple of the 128 SMs. The
    grid is then one block a tile, with no fixup.
  - The last group of a chunk with fewer than 256 routed experts has fewer tiles, and its K ranges are split between
    blocks with a fixup kernel.
  - That split decides the FP32 summation order. Any change must reproduce it, which `mul_mat_q_ada` does: same
    grid, same split, same fixup kernel.

### Measurements (nsys per launch, 16k-token layer, old kernel structure)

| Variant of the kernel | µs a launch (avg gate/up + down) |
| --- | --- |
| as is | 177 |
| no global loads after the first K step (compute only) | 143-150 |
| no dot (loads, conversion, syncs only) | 105 |
| no loads, epilogue cut to 2 ops an element | 108-112 |

- The loads are only partly hidden: the kernel (177) takes ~30 µs more than its compute alone (145). The 105 µs the
  loads take by themselves overlap with the dot only as far as one block's eight warps allow.
- Even the bare MMA + shared-memory skeleton runs at ~44% of the tensor peak.

### Microbenchmarks

`scratch/imma_rate.cu` and `scratch/epi_rate.cu` (not in the branch):
- `mma.m16n8k16.s8` runs at 678 TOPS, the same rate as `m16n8k32` (the per-16 shape costs nothing by itself).
- `I2F.S32` runs at ~78% of the rate of an FADD-based conversion.
- **The epilogue is the ceiling.** mul_mat_q's epilogue for the NVFP4 per-16 scales: two int-to-float conversions,
  one FMUL and two FFMA an element and 32 values, against two MMAs. Run from registers alone, with nothing loaded,
  that pattern reaches **296-339 TOPS** (8 or 16 warps an SM, 4-16 MMA pairs in flight). A folded form (bias the MMA
  accumulator by 1.5·2^23; one FADD and three FFMA, exact) reaches 314-348 TOPS. So about 50% of the int8 peak is the
  ceiling for this format's integer path on Ada. mul_mat_q reaches ~120-145 TFLOP/s on full tiles.

### Attempts that gave the same bits but no speed (not in the branch)

1. **mul_mat_q with the biased int-to-float conversion instead of I2F.** No change: 0.97-1.03 of the old time.
2. **A 16-warp kernel with its own tiling** (128 registers, 32×32 warp tiles), a cp.async pipeline and the folded
   conversion: 1.05-1.2× slower at 4k-16k. The smaller warp tiles need more shared-memory loads an MMA, it spilled at
   J = 128, and its compute-only time was 163 µs against mul_mat_q's 145. 8-warp variants with 32×64 and 64×32 warp
   tiles were within noise of mul_mat_q.
3. **mul_mat_q's dot with the loops reordered** (k outer) and/or the folded conversion: within ±5%, no consistent sign
   (the desktop was using the GPU heavily during these runs).

All bitwise variants passed the old-vs-new test; a negative control (an unfused accumulation) fails it with 68
mismatching cases.

### Around MMQ (the 16k-token layer)

| Kernel | Per layer | Note |
| --- | --- | --- |
| `quantize_mmq_q8_1` of the activations | 662-712 µs | 131,072 routed rows: every token quantized 8 times, and 302 MB written |
| `h_to_f` widening first (int8 hc path) | ~160 µs a 13k-token call | engine profile; FP16 → FP32 of the layer's rows |
| `swiglu_kernel` + H quantize | 31.5 + 7.3 µs a group | H (FP32) written and read back |
| `moe_combine_kernel<8>` | 1.07 ms a call (26k profile) | 907 GB/s, 90% of the DRAM peak; a 4-wide form ran at the same speed |

The combine was left unchanged: its order of FP32 sums must stay, and with that order no form reads fewer bytes.

## Changes, file by file

Every change is an Ada branch (`#if BASALT_CUDA_CC == 89`, a compile definition; `BASALT_ADA` in expert_mmq.cpp) or a
new Ada-only file.

- **`src/prefill/mmq/mmq_ada.cuh` (new; included by mmq.cuh in the sm_89 build only).** `mul_mat_q_ada<J>`: mul_mat_q's
  stream-k branch for NVFP4, line for line, with these differences:
  - **Pipeline.** The next 128 activation values (cp.async into a second buffer) and the next 256 weight values
    (cp.async of the raw NVFP4 blocks) are in flight during the current step's MMAs.
  - **Conversion.** The raw blocks are converted to mul_mat_q's tile in shared memory by `convert_x`
    (`ggml_cuda_mmq_load_tiles_nvfp4` reading shared instead of global memory).
  - **Everything else is mul_mat_q's.** The dot is `ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma`, unchanged, on the same
    tiles in the same order. The write-back is `ggml_cuda_mmq_write_back_mma`; the fixup is
    `mul_mat_q_stream_k_fixup`.
  - **Shared memory.** 99.3 KB at J = 128 (the sm_89 limit is 99 KB = 101,376 B).
  - **Optional `y_rows`.** Activation row r is row `y_rows[r]` of `y`. Columns past an expert's rows (computed, never
    written) read the expert's first row.
- **`src/prefill/mmq/mmq.cuh`** (Ada blocks after all of the file's line-numbered code):
  - `launch_mul_mat_q_ada` repeats `launch_mul_mat_q_impl`'s stream-k grid, fixup buffer and fixup launch.
  - `mul_mat_q_ada_J` checks the arguments and repeats `mul_mat_q_switch_J`'s choice of J.
  - `mul_mat_q_case<NVFP4>` takes mul_mat_q_ada when it is on and K ≥ 1024. These are the gate/up products. The down
    products (K = 512, only 2 pipeline steps) stay on mul_mat_q, where mul_mat_q_ada measured 4-11% slower.
  - `mul_mat_q_load<NVFP4>` also loads mul_mat_q_ada's kernels.
  - Declarations of `mul_mat_q_nvfp4_rows` and `mul_mat_q_nvfp4_rows_fit`.
- **`src/prefill/mmq/instances/mmq_nvfp4.cu`:** `mul_mat_q_nvfp4_rows` (y_rows products, mul_mat_q_ada only; it aborts
  rather than compute without the table) and `mul_mat_q_nvfp4_rows_fit`.
- **`src/prefill/mmq/mmq_host.cu`:** `mmq_ada_on` / `mmq_ada_set` (the switch: environment `BASALT_ADA_MMQ=0` turns
  it off) and the launch counter the tests read.
- **`src/prefill/moe_mmq.cu`:**
  - `Context::run` passes `Product::y_rows` to `mul_mat_q_nvfp4_rows`.
  - New entry points: `ada_kernels`, `ada_kernels_on`, `ada_kernel_launches`, `ada_rows`.
  - `swiglu_quantize`: `swiglu_kernel`'s expression and `quantize_mmq_q8_1<D4>`'s in one kernel; H is not written.
  - `quantize_f16`: `quantize_mmq_q8_1<D4>` of FP16 rows, widened exactly in registers.
  - Both new kernels sit in this file, built with the same `--use_fast_math` as `quantize.cu`; the tests compare their
    bytes with the two-kernel forms.
- **`include/basalt/prefill/moe_mmq.hpp`:**
  - Additive, inside `#if BASALT_CUDA_CC == 89`: `Product::y_rows` / `y_rows_total`, and the declarations of the
    functions above.
  - No existing signature changed.
- **`src/models/qwen4exp/prefill/expert_mmq.cpp`** (`#if BASALT_ADA`; the Blackwell text is kept verbatim in the
  `#else`):
  - `prepare_products` quantizes the layer's T token rows once, from `mixed_h` (`quantize_f16`) when the int8 hc path
    left only the FP16 rows. This skips `h_to_f`; `mixed32()` still widens lazily for any other reader.
  - The gate/up products read them through `m.src_dev` (`y_rows`).
  - SwiGLU goes straight to `Hq` (`swiglu_quantize`). It falls back to the old calls when the sm_89 kernels are off or
    a shape is not covered (`gu_token_rows`, `swiglu_quantize` returning false).
- **Tests and CMake:**
  - `tests/kernels/ada/moe_mmq_ada_test.cpp` (new) and `cmake/ada/moe.cmake` (the placeholder filled): ctest
    `moe_mmq_ada_test`, label `ada`. `--bench` runs the A/B.

## Tests

### `moe_mmq_ada_test`: old vs new, bit for bit

Command: `ctest --test-dir build-ws -R '^moe_mmq_ada_test$' --output-on-failure` (or `build-ws/moe_mmq_ada_test`).
Result: **PASS (0 failures)**, ~20 s.

**Layer cases.** Each runs `expert_mmq.cpp`'s sequence at kA3b shapes (hidden 2048, ff 512, 256 experts, top 8)
three ways:
1. Old: mul_mat_q; activations quantized once a routed row from FP32; swiglu + quantize.
2. mul_mat_q_ada on the same routed activations.
3. The full sm_89 path: token rows from FP16, `y_rows`, `swiglu_quantize`.

Both in place (`point_group`, the resident/staged walk) and gathered (`gather_native_group`, the streamed walk). GU
(FP32) and the down rows (FP32) are compared byte for byte with run 1, and the test checks that the gate/up products
really ran on the new kernel (launch counter).

| Case | Tokens a chunk |
| --- | --- |
| uniform routing | T = 1, 7, 61, 333, 1024, 4096, 16384 |
| skewed routing (Zipf 0.6 / 1.0) | T = 1536, 4099 (one expert gets up to 1347 rows) |
| adversarial activations: zero rows, ×1e4, ×1e-6, single spikes, rows of 2^±20 range | T = 2048 |
| adversarial weights: every UE4M3 byte class (0, 0x7F, bit 7 set, subnormals, 0x7E) and runs of ±6 codes | T = 1000, 3000, 8192, also with adversarial activations |

- T = 1, 7 and 61 leave the last group short of 16 experts: the stream-k split and fixup path.
- The activations are FP16-representable (the int8 hc path's image), so runs 1 and 3 see the same values.
- All bitwise equal.

**`quantize_f16` cases.**
- Rows of every FP16 class: ±0, subnormal, 65504, ×1e4, inf, NaN, zero rows.
- Shapes: 1 / 3001 / 77 rows, including cols 2000 with ld 2004.
- Compared against `quantize` of the widened rows. All bitwise equal.

**`swiglu_quantize` cases.**
- 1 to 5000 rows, 0 to 16 experts' tails, gate|up and interleaved layouts, n_ff 512 and 136.
- Values ±inf, NaN, ×1e6, ×1e-30, and zero rows.
- Compared against `swiglu` + `quantize`. All bitwise equal.

**Product cases.**
- 16 experts at max rows 1..300 (every J), K = 2048 and 512. The new kernel ran at K = 2048 and the old at 512, as
  intended.
- 1-14 experts (the fixup path) at K = 2048.
- 200-row weights (mul_mat_q's fallback tiles) and K = 1152 (not a multiple of 256) stay on mul_mat_q. K = 1280 runs
  the new kernel.
- All bitwise equal.

**Negative controls** (made, run, reverted):
- Accumulating with a separate FMUL + FADD instead of the FFMA: 68 failures, one-ulp differences.
- Reassociating SwiGLU's product to `g/(1+e^-g) * (u * s)`: 32 failures, in the swiglu and layer cases.
- Swapping the contraction of `C0*dA0 + C1*dA1` does **not** fail. This is expected: both products are exact in
  FP32 (|C| < 2^15, a UE4M3 scale has at most 4 significant bits), so the order cannot matter there.

### Full ctest, clean build

Command: `ctest --test-dir build-clean --output-on-failure`. `build-clean` was configured and built fresh (the
contract's configure, ccache, `-j 4`) at d1997b1, then rebuilt at 03a09de, whose only change is a comment.

**`99% tests passed, 2 tests failed out of 309`** (1,707 s). The two failures are the known ones listed in
STATUS-integration.md, `path_utf8_test` and `loader_test`. `pdl_order` is disabled on sm_89.

- `moe_mmq_ada_test` passed (29 s).
- `prefill_mmq_nvfp4_test`, `moe_fp4_tma_test`, `prefill_fp4_test` and `fp4_route_test` passed.
- The first full run, at d1997b1, also failed `model_layering`: a comment in mmq.cuh named the model. 03a09de fixes
  the comment and nothing else; `model_layering` passes.

### Blackwell unchanged

`scratch/bw_check.py` preprocesses each changed source at 1610a31 and at HEAD with `nvcc --dryrun`'s own `-E`
commands, for both the host pass and the device pass, without line markers:
- Sources: `moe_mmq.cu`, `mmq_host.cu`, `instances/mmq_nvfp4.cu`, `instances/mmq_q4_k.cu`, `instances/mmq_q8_0.cu`,
  `expert_mmq.cpp`.
- Targets: `BASALT_CUDA_CC=120` sm_120a, `121` sm_121a, and the Blackwell build's PEER_ADA pass (`BASALT_CUDA_CC=120`,
  sm_89).

Result: **all identical**, byte for byte, error-message line numbers included. The first version shifted
`CUDA_CHECK`'s `__LINE__` in mmq.cuh; the include now sits after that code. The MMQ code other models use is therefore
unchanged in every Blackwell build, Ada peer pass included.

## Performance (A/B)

**Command.** `flock /tmp/claude-1000/ada-gpu-bench.lock build-clean/moe_mmq_ada_test --bench [--products] 1024 4096 16384`.
- One expert layer, synthetic NVFP4 experts (every code, scales 2^-4..2^2), uniform routing, in place.
- old = `BASALT_ADA_MMQ=0` (mul_mat_q, routed-row quantize from FP32, swiglu + quantize); new = the sm_89 path.
- Alternated old/new: 7 pairs of 10 runs each, medians.
- The GPU's load from other processes is sampled with nvidia-smi before each pair, after 300 ms idle.

Final A/B runs, `build-clean`, commit 03a09de. TFLOP/s count the layer's useful products
(2 × rows × (1024 × 2048 + 2048 × 512)).

**The expert layer as expert_mmq.cpp runs it, in place (the resident / staged walk), uniform routing:**

| Tokens a chunk | Largest expert (rows) | Old µs (TFLOP/s) | New µs (TFLOP/s) | New / old | Other GPU load before each pair (%) |
| --- | --- | --- | --- | --- | --- |
| 1,024 | 46 | 1136 (45) | 985 (52) | **0.867** | 1 1 1 1 1 1 1 |
| 4,096 | 158 | 2257 (91) | 2034 (101) | **0.901** | 2 2 2 26 26 26 35 |
| 16,384 | 572 | 7005 (118) | 6044 (136) | **0.863** | 5 2 2 3 3 3 14 |

**Gathered (the streamed walk's group copies, `--gathered`):**

| Tokens | Old µs | New µs | New / old | Other load (%) |
| --- | --- | --- | --- | --- |
| 1,024 | 1479 | 1435 | 0.970 | 2 2 1 1 1 19 19 |
| 4,096 | 2954 | 2790 | 0.944 | 1 1 1 54 54 1 1 |
| 16,384 | 8203 | 7089 | 0.864 | 2 81 81 26 26 4 4 |

The gather copies are the same on both sides, so the ratio is closer to 1 at small chunks.

**Skewed routing (Zipf 0.6 over the experts, `--skew 0.6`), in place:**

| Tokens | Largest expert (rows) | Old µs | New µs | New / old | Other load (%) |
| --- | --- | --- | --- | --- | --- |
| 4,096 | 1326 | 2878 | 2547 | 0.885 | 5 7 7 4 4 4 33 |
| 16,384 | 5371 | 7941 | 6987 | 0.880 | 9 5 5 6 6 8 8 |

**The 32 MMQ products alone (`--products`, both on the routed activations):**

| Tokens | Old µs (TFLOP/s) | New µs (TFLOP/s) | New / old | Other load (%) |
| --- | --- | --- | --- | --- |
| 1,024 | 1074 (48) | 938 (55) | 0.873 | 4 4 26 26 26 19 19 |
| 4,096 | 2132 (97) | 2026 (102) | 0.950 | 17 17 17 18 18 5 5 |
| 16,384 | 5737 (144) | 5739 (144) | 1.000 | 4 84 84 3 3 1 1 |

At 16k tokens the whole gain comes from the helpers: the products are even there, because the gate/up gain at
J = 112 (−6%) is absent at J = 128. At 1k-4k the pipeline also helps the products.

**Noise.** A rerun of an unchanged binary varied by up to ±4% a cell on this shared GPU (e.g. 16k in place: 0.860,
0.874, 0.863 over three sessions). The gains above are larger than that.

**What the bench leaves out, and what it costs the old path.**
- It does not include the engine's FP16 → FP32 widening (`h_to_f`, ~160 µs a 13k-token layer in the engine
  profile). The old path pays it whenever the int8 hc path ran; the new path skips it. So the engine's gain a layer
  is a little larger than the table's.
- `moe_combine` and the streamed walk's `copy16_group` are outside the layer bench and unchanged.

**Per kernel** (nsys, gate/up | down, µs a launch):

| Tokens | mul_mat_q | mul_mat_q_ada |
| --- | --- | --- |
| 1k | 39.5 \| 20.8 | 33.7 \| 22.8 |
| 4k | 77.7 \| 42.7 | 71.1 \| 47.5 |
| 16k, J = 112 | 220.9 \| 129.3 | 207.4 \| 134.4 |

The down products therefore stay on mul_mat_q.

**Helpers at 16k tokens, a layer.**
- Activation quantize: 662-712 µs → 214 µs (one row a token).
- SwiGLU + H quantize: 16 × 38.8 µs → 16 × 15.6 µs.

**Whole-chunk effect (estimate).** In the 26k-token engine profile, the parts these changes touch were:
- MMQ gate/up ≈ 17% of GPU time,
- activation quantize ≈ 2.4%,
- swiglu + H quantize ≈ 3%,
- `h_to_f` 0.9%.

With the measured cuts, that is roughly 5-6% less GPU time a prompt chunk at 16k-26k tokens. Not measured end to end:
the contract does not allow running the engine. The integrator's gates will show it.

## Deviations

1. **`moe_mmq.hpp` gained Ada-only members and functions** (`Product::y_rows`, `y_rows_total`, `ada_kernels`,
   `ada_kernels_on`, `ada_kernel_launches`, `ada_rows`, `swiglu_quantize`, `quantize_f16`). They are additive, inside
   `#if BASALT_CUDA_CC == 89`, and no existing signature changed. The header is moe_mmq.cu's own, but it is not named
   in the workstream's file list.
2. **`expert_mmq.cpp`'s sm_89 path no longer writes `m.H`, and `m.Xq` holds T token rows, not T·K routed rows.**
   Nothing else in the MMQ path reads either (checked: `Xq` and `H` are read only by expert_mmq.cpp on this path; the FP4
   and fused paths are not taken on sm_89). Buffer sizes are unchanged.
3. **The old path is a runtime switch**, `BASALT_ADA_MMQ=0` or `mmq::ada_kernels(false)`, not a second build. It
   restores the whole old sequence: mul_mat_q, routed-row quantize, swiglu + quantize.

## Open problems and proposals

- **The MMQ dot is ~50% of the time of a layer it could be.** On sm_89 the per-16-scale epilogue (≥ 4 FP32 ops an
  element and 32 values against an 8-clock MMA) caps this integer path near 300-350 TOPS. A faster prompt expert GEMM
  needs fewer float operations per MMA. Candidates:
  - A per-32-scale weight format (one FFMA fewer and k32 MMAs), which changes the pack.
  - An exactly representable fold of the two per-16 scales into the integer domain. I found none that fits int8:
    6 × 15 > 127.
- **copy16_group** (2.9% of GPU time at 26k: the streamed walk gathers each group of 16 experts from the staging ring
  into a group buffer). The ring holds two groups (`STAGE >= 2 * MMQ_GROUP`), so the streamed walk could read its
  experts in place through `point_group`, as the staged walk does, and give the ring slots back after the group's down
  product.
  - That is a change to `experts.hpp`'s `in_place` / `group_gather` conditions and the slot-release events, outside
    this workstream's files. The MMQ side already supports it, and the layer test's in-place mode covers the kernels.
  - Estimated gain: most of the 2.9%. Proposed for the integrator or a follow-up.
- **moe_combine** is at 90% of the DRAM bandwidth. Fewer bytes would need the down product to keep its FP32 rows in L2
  until the combine, which the group order (experts by group, tokens' slots in top-k order) does not allow without
  changing the summation order.
- **The scratch microbenchmarks** (`imma_rate.cu`, `epi_rate.cu`, `combine_bench.cu`) are not in the branch. They can
  be added on request.
