# WS-HCS status: a shorter hyper-connection read for decode (sm_89)

Branch `worktree-agent-aec68b79f00213f07`, on `ada-sm89` (1610a31). Every change is additive behind `BASALT_ADA` /
`BASALT_ADA_DEVICE`, or in an Ada-only file (`cmake/ada/hcf.cmake`, `tests/kernels/ada/hc_fp8_mix_short_parity.cu`).

**Outcome:** the decode hc read at T = 1..8 is a new three-kernel "short read", bit-identical to the four-kernel
encoded route it replaces. T = 1 (the engine's case on Ada, see Open problems 1): **8.9 -> 7.0 us hot (-22 %),
9.9 -> 9.3 us cold (-6 %)**; T = 2..8 similar (table below). The old route stays selectable: `BASALT_HC_READ=old`
(read at each call) sends every window to it, and `Route::EncodedPlain` / `Route::Encoded` remain in `read_on`.

## What changed

### `src/models/qwen4exp/kernels/hc_fp8_mix.cu` (Ada-only section "the short read")

The old Ada route: `combine_stream_encode` -> `down_small_ada` -> `finish_small_down` -> `grouped_up_kernel`. The short
read keeps every operation and its order (so every output bit), in three kernels:

1. **`combine_short_ada`**: `combine_stream_encode`, with
   - the norm gain and the four injection rows loaded before the reduction (the old kernel loads them after it), but
     issued after the row's own loads. Measured: an SM fills from L2 at about 40 bytes a cycle, and a combine CTA
     loads ~40 KiB (R, block output, gain, 16 KiB of injection rows), so at T = 1 (four working CTAs) the order of the
     loads is the critical path: loads done 2300 -> 1430 cycles, kernel -0.3 us. Loading the constants *first* was
     no better than the old kernel.
   - its 16 extra CTAs prefetch (`prefetch.global.L2`) the down product's rows and then the up product's (the old
     route: 8 CTAs the down rows here, the up rows from the down kernel).
2. **`down_short_ada`** (one CTA = 16 rank rows x one K segment x 8 tokens, 4 warps, 256 CTAs at T <= 8):
   - `down_small_ada`'s shared layout and fragment addressing; each warp forms the FP32 partials `d` of its stage's
     four k32 blocks (`mma_fp8_e4m3` without its final add: the same two f16 MMAs from zero), the partials go to
     shared memory, and each segment sum is `0 + d0 + d1 + ... + d15` in k order, as `down_small_ada`'s single warp
     chains them (the old kernel: one warp, 64 MMAs of 32 cycles each, serial on one SM sub-partition).
   - **the transposed MMA:** the k block as `W X^T` (16 rank rows the MMA's M from the weight tile, 8 tokens its N
     from the code tile) instead of `X W^T` (16 token rows of which at most 8 are used). One MMA pair a k block
     instead of two. A product keeps its f16 MMA k position (the fragment permutation is the same for A and B), and
     sm_89's `mma.sync m16n8k16 f16` gives an element the same bits in either operand role: the test's probe
     compares 4.2 M elements (random, tiny, large opposite products among small ones, exact cancellations): 0
     differ, while reversing k inside each 16-wide half changes 16 % of them (the probe sees summation order). HMMA
     on the 4090 is 32 cycles a sub-partition (measured), so this halves the down product's tensor time.
   - **no finish kernel:** after its partial stores, a barrier and one thread's `atom.add.acq_rel.gpu` ticket on a
     counter per (row block, column tile); the 16th CTA of the row block reads the 16 partials (`ld.cg`), reduces them
     in segment order with `finish_small_down`'s `fmaf` chain, applies the same SiLU and writes the FP32 rank vector.
     It zeroes its counter for the next read (counters are zeroed once when the scratch is allocated). No CTA ever
     waits for another, so there is no residency requirement (tested beside a kernel holding 122 of 128 SMs).
   - the column tile's first CTA sums the injection partials (`finish_small_down`'s order) while its operands load.
   - the rank vector is written in 8 copies (`kLatentReplicas`); up CTA i reads copy i % 8. With one copy, 256 CTAs
     reading the same 1 KiB were an L2 hot spot: the up kernel's operands arrived ~1000 cycles later (-0.9 us of the
     read at T = 1 hot when fixed; 16 and 32 copies measured the same as 8).
3. **`up_short_ada`**: `grouped_up_kernel<Sg, 16, false>` (same tile, weight staging, MMA chain, scales, epilogue)
   that quantizes the rank vector itself as `finish_small_down` does: the FP32 vector staged first by `cp.async` (its
   own group), then per token the maximum of the absolute values (`fmaxf`: order-free; NaN inputs give the same
   scale 0 either way), `max / 448`, `1 / scale`, the E4M3 codes into the staged layout, all while the weight tiles
   load. A warp's tokens are quantized together (their shuffles and divisions interleave), and only the tile's first
   4 x PerWarp columns (PerWarp 1, 2, 4 picked by the launch), the rest zero like the old zero-filled rows.
4. Scratch: each slot gets the rank vector copies (8 x 64 tokens x 1 KiB = 512 KiB) and the ticket counters (512 B);
   the whole scratch is zeroed once at allocation. Total extra VRAM: ~1 MiB.
5. Dispatch: `hc_fp8_mix_read` sends T <= `kShortColumns` (8) to the short read unless `BASALT_HC_READ=old`;
   `read_on(Route::Short)` takes windows to `kShortMaxColumns` (64; more aborts with a message).

### `src/models/qwen4exp/kernels/hc_fp8_mix_internal.hpp`

`kShortColumns = 8` and `Route::Short` (Ada only).

### `tests/kernels/ada/hc_fp8_mix_short_parity.cu` (new; registered in `cmake/ada/hcf.cmake`, label `ada`)

Reuses WS-HCF's harness. Short read against the four-kernel route (`Route::EncodedPlain`), bit for bit:
- the transposed-MMA probe (above);
- modes none / block / parts, injection on and off, out of place and in place, T = 1..17, 20, 24, 31, 32, 33, 40,
  47, 48, 49, 63, 64, random and adversarial data (zero rows, a spike among tiny values, saturated gates, infinite
  block outputs and their NaNs, near-epsilon rows, all-equal rows), two weight sets (one with large codes), every
  output (R_out, mixed, inject_out) and nothing written past the window;
- the dispatch against the route it takes, T 1..80, and with `BASALT_HC_READ=old`;
- 128 chained in-place reads, eager and as a graph replayed 3 times, T 1, 2, 4, 8, 16, 33, 64 (counters reset);
- the read beside a kernel holding 122 SMs.

`--bench`: A/B in the same binary, old and new graphs alternated (ABAB, `--pairs`, default 7), each value the median
of `--reps` (21) replays of 48 consecutive reads, the median of the pairs reported with the GPU utilization
(`nvidia-smi`, after 100 ms idle) before each pair.

### Not changed

`include/basalt/kernels/fp8_tma/common.cuh` (the down kernel's MMA without the add is a local helper with the same
instructions), `combine_stream_encode`, `down_small_ada`, `finish_small_down`, `grouped_up_kernel` (the old route
runs exactly as before), every caller.

**Blackwell unchanged:** `hc_fp8_mix.cu`, `hc_fp8_mix_ref_parity.cu`, `hc_fp8_mix_parity.cpp` (every file that
includes a changed file) preprocessed for `BASALT_CUDA_CC=120`, `-arch=sm_120a`: device pass (nvcc's own `gcc -E`
command from `nvcc --dryrun`, `__CUDA_ARCH__=1200`) and host pass (the same without the arch defines), base 1610a31
(`git archive`) against this branch: token streams identical after normalising the checkout path and the
`__LINE__` constants of `FP8_TMA_CUDA_CHECK`.

## Tests

RTX 4090, CUDA 13.3; configured as in CONTRACT.md section 7 with ccache, built with `-j 4`.

| test | command | result |
| --- | --- | --- |
| `hc_fp8_mix_short_parity` (new) | `ctest --test-dir build-clean -R '^hc_fp8_mix_short_parity$'` | PASS (0 failures): probe 4194304 elements, 0 differ (k reversed: 1329861 of 8388608 differ); every mode / inject / in-place / width / data / weight set: 0 values differ, nothing written past the window; dispatch and `BASALT_HC_READ=old` vs the route taken: 0; chains (eager, graph 3rd replay) 0; beside the 122-SM kernel (reads inside it 5 of 5): 0 |
| `hc_fp8_mix_ref_parity` | `ctest --test-dir build-clean -R '^hc_fp8_mix_ref_parity$'` (the dispatch, now the short read at T 1..8) | PASS. Against the CPU reference: mixed max 0.00439 (limit 3e-2), rms 0.00376, R_out 9.12e-8, inject 5.72e-7 (the same values as WS-FP8 and WS-HCF); width invariance T 1..8 bitwise |
| `hc_fp8_mix_parity` | `ctest --test-dir build-clean -R '^hc_fp8_mix_parity$'` | PASS, 0 window/token mismatches, checksum 9f73750597425952 (unchanged) |
| full suite, clean build dir | `cmake --build build-clean -j 4` then `ctest --test-dir build-clean --output-on-failure` | **`99% tests passed, 2 tests failed out of 309`**; the failures are `path_utf8_test` and `loader_test`, the known pre-existing ones (STATUS-tests item 9); 16 skipped / disabled as before (`hc_fused_parity` skips with 77 on Ada) |
| Blackwell preprocessing | see "Blackwell unchanged" | identical token streams |

Output bits: no output of the read changed (every comparison above is bitwise, and the checksum of
`hc_fp8_mix_parity` is the old one).

## Performance

`build-clean/hc_fp8_mix_short_parity --bench-only --pairs 7 --widths 1,2,4,8,16` under
`flock /tmp/claude-1000/ada-gpu-bench.lock`: us per read, 48 consecutive reads in a graph, each value the median of
21 replays, old (four kernels) and new (short) alternated, 7 pairs, the medians. Cold: the reads cycle through 24
weight sets (96 MiB, more than L2). Injection on; parts c_k 8; none in place (as `gr_read`). util: the GPU's
utilization (other users: the desktop, other agents' tests) before the pairs, min..max %.

| T | mode | weights | old | new | new - old | ratio | util |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | none | hot | 8.89 | 6.81 | -2.08 | 0.766 | 3..13 |
| 1 | none | cold | 9.76 | 9.17 | -0.59 | 0.940 | 13..22 |
| 1 | block | hot | 9.07 | 7.04 | -2.03 | 0.776 | 19..22 |
| 1 | block | cold | 9.92 | 9.26 | -0.66 | 0.933 | 13..19 |
| 1 | parts | hot | 10.15 | 8.19 | -1.96 | 0.807 | 13..13 |
| 1 | parts | cold | 11.07 | 10.60 | -0.47 | 0.958 | 0..0 |
| 2 | none | hot | 8.93 | 7.00 | -1.94 | 0.783 | 0..0 |
| 2 | none | cold | 9.83 | 9.24 | -0.60 | 0.939 | 21..21 |
| 2 | block | hot | 9.13 | 7.23 | -1.90 | 0.792 | 24..24 |
| 2 | block | cold | 10.00 | 9.30 | -0.70 | 0.930 | 100..100 |
| 2 | parts | hot | 10.20 | 8.38 | -1.81 | 0.822 | 24..24 |
| 2 | parts | cold | 11.17 | 10.84 | -0.34 | 0.970 | 8..8 |
| 4 | none | hot | 9.09 | 7.30 | -1.79 | 0.803 | 8..8 |
| 4 | none | cold | 9.98 | 9.26 | -0.72 | 0.928 | 5..8 |
| 4 | block | hot | 9.26 | 7.49 | -1.77 | 0.809 | 5..19 |
| 4 | block | cold | 10.08 | 9.27 | -0.81 | 0.920 | 19..22 |
| 4 | parts | hot | 10.36 | 8.64 | -1.72 | 0.834 | 22..42 |
| 4 | parts | cold | 11.35 | 10.82 | -0.53 | 0.953 | 21..42 |
| 8 | none | hot | 9.30 | 7.97 | -1.33 | 0.857 | 18..21 |
| 8 | none | cold | 10.22 | 9.37 | -0.85 | 0.916 | 0..18 |
| 8 | block | hot | 9.47 | 8.12 | -1.35 | 0.857 | 0..7 |
| 8 | block | cold | 10.28 | 9.78 | -0.49 | 0.952 | 7..23 |
| 8 | parts | hot | 10.62 | 9.28 | -1.34 | 0.873 | 23..23 |
| 8 | parts | cold | 11.51 | 11.18 | -0.33 | 0.971 | 23..47 |
| 16 | none | hot | 9.77 | 9.47 | -0.30 | 0.969 | 22..47 |
| 16 | none | cold | 10.75 | 10.66 | -0.09 | 0.992 | 22..24 |
| 16 | block | hot | 9.96 | 9.60 | -0.36 | 0.964 | 22..24 |
| 16 | block | cold | 10.88 | 11.26 | +0.38 | 1.035 | 22..25 |
| 16 | parts | hot | 11.20 | 10.99 | -0.21 | 0.981 | 25..25 |
| 16 | parts | cold | 12.22 | 12.98 | +0.76 | 1.062 | 25..33 |

T = 16 is not dispatched to the short read (mixed, cold slower). The old route's numbers match WS-FP8's and WS-HCF's
(T = 1 block 8.73-8.94 hot, 9.70-9.75 cold). Parts mode costs ~1.1 us more than block mode in both routes (likely the combine's
`c_k` loop, a runtime trip count whose loads are not hoisted; not investigated: the Ada engine flushes the combine
first and reads in block or none mode, `record_layer.cpp` with `dec_hc` off).

Per kernel (nsys `--cuda-graph-trace=node`, medians, T = 1 block; the gap before each kernel ~0.06 us in both routes):

| kernel | old hot | old cold | | kernel | new hot | new cold |
| --- | --- | --- | --- | --- | --- | --- |
| `combine_stream_encode` | 2.46 | 2.50 | | `combine_short_ada` | 2.08 | 2.21 |
| `down_small_ada` | 2.82 | 3.07 | | `down_short_ada` | 2.69 | 3.58 |
| `finish_small_down` | 1.63 | 1.73 | | - | | |
| `grouped_up_kernel` | 2.30 | 2.78 | | `up_short_ada` | 2.37 | 3.52 |

Cold: the read's 4 MiB of weights come from DRAM; the prefetch issued at the combine's start does not land before the
down and up kernels need them, and the short read leaves the prefetch less time than the old route did (the finish
kernel was 1.7 us of slack). See Open problems 2.

How it got there (T = 1 block hot / cold, same bench, fewer pairs; old ~8.9 / 9.8 throughout):

| step | new hot | new cold |
| --- | --- | --- |
| finish removed: ticket in the down kernel, up quantizes (one warp a down CTA) | 8.73 | 9.49 |
| k blocks over four warps (ordered sum), loads hoisted in the tail and the quantization | 8.21 | 10.54 (the up prefetch from the down CTAs: the ticket's fence waited for it) |
| prefetch moved to extra CTAs, `acq_rel` ticket, injection sums early, rank vector staged first, quantize only the window | ~8.6 | ~9.5 |
| rank vector in 8 copies (L2 hot spot) | 8.00 | 9.51 |
| warp's tokens quantized together, PerWarp by width | 7.98 | 9.54 |
| `combine_short_ada`: constants preloaded, its CTAs prefetch down and up rows | 7.40 | 9.36 |
| transposed down MMA | 7.14 | 9.09 |
| combine loads the row first, then the constants | 7.00 | 9.28 |

Measured while building it (clock64 stamps in the kernels, not committed; T = 1 hot, cycles from a CTA's start):
- down: operands in shared memory ~1550, the MMAs ~800 (four warps x 8 MMAs), segment sum + stores + ticket ~1150;
  the last CTA: partials loaded ~1100 after its ticket, SiLU and stores ~650.
- up: rank vector staged ~1050 (2000 with one copy: the hot spot), quantized ~800 later, weights ~2000, MMA and
  epilogue ~1400.
- combine (T = 1, four working CTAs): row loaded ~1430 (2300 with the constants loaded first), reduced +760,
  normalized / dots / maximum +870, end +750.
- HMMA.16816.F32 on the 4090: 32 cycles a sub-partition, latency ~33 (probe); an SM fills from L2 at ~40 B a cycle
  (probe: 64 KiB in ~2200 cycles); an empty 256-CTA kernel costs 0.9 us in a graph, with one load 1.1 us.

## Deviations

1. CONTRACT section 7 says `-j 3`; the workstream brief said `-j 4`, used.
2. The transposed MMA relies on an empirical property of sm_89's MMA (an element's bits do not depend on which
   operand holds which factor). It is tested (the probe, sensitive to k order, and the full reads), not documented by
   NVIDIA. If the integrator wants no such reliance, `DownShort` could go back to `down_small_ada`'s form at a cost of
   ~0.25 us per read (measured during development: T = 1 block hot 7.40 -> 7.14 us, cold 9.36 -> 9.09 us when it went in).
3. The ticket uses an `atom.add.acq_rel.gpu` and `ld.global.cg` for the partials (the PTX acquire/release pattern), no
   floating-point atomics: the reduction order is fixed whichever CTA is last.

## Open problems / proposals (outside WS-HCS's files)

1. **The engine reads one token at a time on Ada.** `fused_gr.cu` `a3b_read_multi` (and `gr.cu`) issue n reads of
   T = 1 for an n-token verify window, so the ~320 reads a window are 80 per token. The read's bits do not depend on
   the window (a tested property of the encoded and short routes: width invariance, and this test at T 1..64), and
   the per-token `FusedGrArgs` of `record_layer.cpp` `gr_read_group` are evenly strided, so one `hc_fp8_mix_read` of
   T = n would give the same bits for a fraction of the time: at T = 4 one short read is ~7.4 us hot against 4 x 7.0
   (or 4 x 8.9 before). The owner of `fused_gr.cu` should check the strides (R, bo, inj, inject_out, mixed) and call
   one read (with a fallback to the loop when they are not uniform).
2. **Cold reads are DRAM-bound.** Each read pulls 4 MiB of weights; in the cold bench (and in decode, 80 x 4 MiB a
   token) the prefetch issued at the read's start cannot land before the down and up kernels need it (~0.75 and
   ~1.3 us of the cold penalty). `HcFusedArgs::pf` (prefetch the next read's weights) is honoured by the Blackwell
   fused read only; on Ada the callers do not set it and `hc_fp8_mix_read` ignores it. Prefetching the next read's
   rows during the attention / MoE kernels before it would take most of the cold penalty away; that needs the callers
   (outside WS-HCS) and a place in the short read to issue it.
3. The short read is slower than the encoded route from ~16 tokens (the down kernel's 8-token tiles load the weight
   tile once per 8 tokens); the dispatch keeps it to 8 tokens. Wider batch windows keep the encoded route.
4. Not done (measured or estimated small): the up kernel in the transposed form (~0.1 us: its MMA is 512 of its
   ~3400 cycles), warp-local staging in the down kernel (all warps wait for the last stage's bytes anyway).
