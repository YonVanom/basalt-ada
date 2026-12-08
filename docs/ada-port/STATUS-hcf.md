# WS-HCF status: the hyper-connection read in one kernel on sm_89

Branch `worktree-agent-a9cd48bfb33fa576e`, on `ada-sm89` (7ff2874). Every change is additive behind `BASALT_ADA` /
`BASALT_ADA_DEVICE`, or in an Ada-only file (`cmake/ada/hcf.cmake`, `tests/kernels/ada/hc_fp8_mix_fused_parity.cu`).

**Outcome:** the fused kernel is done and bit-identical to the four-kernel Ada route. It is **not faster** on the 4090:
- T = 1-2: level (0.98-1.03x)
- T = 4-64: 11-30 % slower

So `hc_fp8_mix_read` keeps the four kernels on Ada (`kFusedDispatch = false`), and the fused kernel stays selectable
(`Route::Fused`).

The measurements below show why. On this card, in a CUDA graph, the gaps between the four kernels are about 0.06 us
each. The read's ~9 us is the stages' own latency chains, and fusing keeps every one of them. The premise of the
workstream, that "each launch inside the graph costs latency the four tiny kernels cannot hide", does not hold on the
4090.

## Design (`src/models/qwen4exp/kernels/hc_fp8_mix.cu`, `hc_fused_read`)

One grid of 256-thread CTAs. A CTA takes its role from a ticket (`atomicAdd` on a counter of the scratch slot, in the
order the CTAs start), not from `blockIdx`:

| tickets | role | same arithmetic and order as |
| --- | --- | --- |
| 4 m | combine: one (token, stream) row | `combine_stream_encode`'s CTA (its constant gain and injection rows loaded before the reduction) |
| 128 a 16-token tile | down: two 16-row tiles of one K segment, a warp each | two `down_small_ada` CTAs |
| m | finish: one token | `finish_small_down`'s CTA |
| 128 a tile | up: two 32-row blocks on the two 128-thread halves (named barriers 1 and 2, immediate ids) | two `grouped_up_kernel` CTAs |

- **Deadlock-free.** A CTA waits only for work of lower tickets:
  - down waits for its tile's combine rows of its stream;
  - finish waits for the tile's 128 down CTAs;
  - up waits for the tile's combine rows (before it requests its weights), then for its finished tokens.

  A lower ticket's CTA has already started and waits only on lower tickets itself, so the grid completes however few
  of its CTAs are resident. The test checks this with one CTA per SM, and beside a kernel that holds 122 of the 128 SMs.
- **Hand-offs.** Writers: stores, `__syncthreads`, then one thread's `__threadfence` + `atomicAdd`. Waiter: one thread
  polls with `ld.acquire.gpu`, then `__syncthreads`. Data produced in the grid is read with `ld.cg` / `cp.async.cg`.
- **Replay.** The last CTA out zeroes the counters (256 bytes per scratch slot, zeroed once when the scratch is
  allocated). The next read and every graph replay start from zero.
- **Shared memory.** 26.9 KiB dynamic, all of L1 as shared memory; 3 CTAs per SM.
- **Scratch.** The rank vectors go to the end of the codes scratch instead of aliasing token 0's down codes, because
  another tile's down CTAs may still read those.
- **Width limit.** Windows up to `kFusedColumns` = 64 tokens.

## Files

- `src/models/qwen4exp/kernels/hc_fp8_mix.cu`:
  - the fused kernel and its roles;
  - `launch_fused`;
  - `Route::Fused` in `read_on`;
  - the dispatch branch, gated by `kFusedDispatch`;
  - the counters in each scratch slot;
  - `set_fused_shared_pad` (tests only: forces fewer CTAs resident).
- `src/models/qwen4exp/kernels/hc_fp8_mix_internal.hpp`: `kFusedColumns`, `kFusedDispatch`, `Route::Fused`,
  `set_fused_shared_pad` (Ada only).
- `tests/kernels/ada/hc_fp8_mix_fused_parity.cu` (new) and `cmake/ada/hcf.cmake` (registers it, label `ada`).

**Blackwell unchanged.** I compared the base commit 7ff2874 with this tree for `BASALT_CUDA_CC=120`,
`-arch=sm_120a`. Device pass: nvcc's own preprocessing command (from `nvcc --dryrun -E`). Host pass: the same command
without the `__CUDA_ARCH__` defines. Files: `hc_fp8_mix.cu`, `hc_fp8_mix_ref_parity.cu`, `hc_fp8_mix_parity.cpp`
(the files that include the changed header). The token streams are identical after normalising the `__LINE__`
constants in `FP8_TMA_CUDA_CHECK`.

## Tests (RTX 4090; build dir `build-ws`, configured as in CONTRACT.md section 7 with ccache; built with `-j 4`)

| test | command | result |
| --- | --- | --- |
| `hc_fp8_mix_fused_parity` (new) | `ctest --test-dir build-ws -R '^hc_fp8_mix_fused_parity$'` | PASS: 0 values differ in bits, fused vs four kernels, in every check of the list below |
| the same, with the fused dispatch temporarily on | `kFusedDispatch = true`, then `build-ws/hc_fp8_mix_fused_parity` | PASS; dispatch vs the route it takes: 0 |
| `hc_fp8_mix_ref_parity`, fused dispatch temporarily on | `build-ws/hc_fp8_mix_ref_parity` | PASS. Worst vs the CPU reference: mixed 0.00439 (limit 3e-2), rms 0.00376, R_out 9.12e-8, inject 5.72e-7 (the same as WS-FP8) |
| `hc_fp8_mix_parity`, fused dispatch temporarily on | `build-ws/hc_fp8_mix_parity` | PASS, 0 mismatches; checksum 9f73750597425952 (unchanged) |
| full suite, as committed | `ctest --test-dir build-ws` | see the summary below |

`hc_fp8_mix_fused_parity` checks:
- every mode (none / block / parts), injection on and off, out of place and in place;
- T = 1..17, 20, 24, 31, 32, 33, 40, 47, 48, 49, 63, 64;
- random data;
- adversarial data: zero rows, a spike among tiny values, saturated gates, infinite block outputs and the NaNs they
  make, near-epsilon rows, all-equal rows, a large-code weight set;
- nothing written past the window;
- dispatch vs the route it takes, T 1..80;
- 128 chained in-place reads, one at a time and as a graph replayed 3 times, at T 1, 2, 4, 8, 16, 33, 64;
- one CTA per SM, and beside a kernel that holds 122 SMs (the reads finished inside it 5 of 5 times): no hang.

Full ctest, as committed (`ctest --test-dir build-ws --output-on-failure`, the full build): **`99% tests passed,
3 tests failed out of 307`** (16 skipped or disabled, as before). The failures are `path_utf8_test`, `loader_test` and
`gdn_window_steps_test`; none is caused by WS-HCF.
- `path_utf8_test` and `loader_test`: known pre-existing failures (STATUS-tests item 9).
- `gdn_window_steps_test`: built from the base commit 7ff2874 in a separate build dir, it fails there too. Its Flash
  geometry's cross-path checks ("split+norm vs dec_gdn_rec", "vs seg_split") report DIFF, and the first of them changes
  between runs (bitwise / DIFF). That points at nondeterminism in the GDN paths, for that test's owner; it reads no hc
  code.

## Performance

`hc_fp8_mix_fused_parity --bench --reps 21` under `flock /tmp/claude-1000/ada-gpu-bench.lock`. Times are us per read:
48 reads in a graph, median of 21 replays. "Cold" means the reads cycle through 24 weight sets. Injection on, parts
c_k 8. The same binary runs both routes; old = `Route::EncodedPlain`.

| T | old block hot / cold | fused block hot / cold | old parts hot / cold | fused parts hot / cold |
| --- | --- | --- | --- | --- |
| 1 | 8.73 / 9.70 | 8.87 / 9.75 | 9.83 / 10.86 | 9.87 / 10.60 |
| 2 | 8.83 / 9.79 | 9.02 / 10.05 | 9.90 / 10.99 | 10.23 / 11.31 |
| 4 | 9.07 / 9.89 | 10.22 / 11.03 | 10.20 / 11.11 | 11.94 / 12.69 |
| 8 | 9.22 / 10.05 | 10.56 / 11.22 | 10.35 / 11.29 | 12.33 / 12.96 |
| 16 | 9.73 / 10.67 | 11.66 / 12.31 | 10.97 / 12.03 | 13.40 / 14.06 |
| 32 | 12.43 / 12.82 | 15.59 / 16.26 | 13.97 / 14.63 | 18.20 / 18.89 |
| 64 | 18.67 / 18.79 | 21.10 / 21.48 | 20.99 / 21.18 | 24.23 / 24.60 |

The old route's numbers match WS-FP8's (T=1: 8.94 / 9.75 / 10.08 / 10.97).

### History (same bench; fused block hot / block cold at T 1, 8)

1. **First version: 8.95 / 11.52 and 14.53 / 16.17.**
   - The tile's last down CTA ran the finish for every token, about 0.75 us a token. Fixed: finish became its own
     role, one CTA a token.
   - Only one CTA per SM ran at a time, although the occupancy API reports 3. The cause:
     `bar.sync %r, 128` with a *register* barrier id makes ptxas reserve all 16 hardware barriers
     (`EIATTR_NUM_BARRIERS 0x10`), and that holds the kernel to one CTA per SM. A microbenchmark confirms it: the same
     trivial kernel with such a barrier runs one CTA per SM; without it, 3. Fixed: immediate ids
     (`EIATTR_NUM_BARRIERS 3`).
2. **With both fixes: 8.96 / 11.78 and 10.66 / 13.10.**
   - Cold reads lost about 2.5 us because every down and up CTA requested its weights (4 MiB) at kernel start, and the
     combine's input loads queued behind them. Fixed: up CTAs request their weights once their tile's combine rows are
     done. Cold T=1 went from 11.43 to 9.70 (my graph driver).
   - Loading the combine's gain and injection rows before its reduction: small gain, kept.
3. **Tried and dropped:**
   - Spreading the down task's 16 k32 block products over the 8 warps (one ordered add chain per task in shared
     memory). Bit-identical, but slower: barriers plus the shared-memory round trip cost more than the chain.
   - A relaxed `__nanosleep` poll: slower; the sleep is coarse.

### Where the time goes

**The four-kernel route in a graph** (T=1 block hot, 48 reads, `nsys --cuda-graph-trace=node`, median per kernel):

| kernel | duration (us) |
| --- | --- |
| `combine_stream_encode` | 2.34 |
| `down_small_ada` | 2.75 |
| `finish_small_down` | 1.54 |
| `grouped_up_kernel` | 2.24 |

The gap before each kernel is 0.06 us. The fused kernel measures 8.61 us in the same driver, against 8.90 us for the
old route.

**Inside the fused kernel** (temporary per-CTA `%globaltimer` / `clock64` stamps, not committed; T=1 hot, medians):

| stage | time after its wait (us) |
| --- | --- |
| combine | 2.5 |
| down | 2.2 (codes from L2 0.3, MMA chain and stores 1.2, fence + atomic 0.3) |
| finish | 1.2 |
| up | 1.4 |

Each hand-off (fence, atomic, the poll seeing it) adds 0.3-0.6 us, about what a kernel boundary costs in a graph.

**The down stage's MMA chain** costs ~600 cycles a k32 round even alone in a microbenchmark:
- `ldmatrix`;
- the exact E4M3→f16 conversions (`F2FP.F16.E4M3.UNPACK_B`);
- two dependent `HMMA.16816.F32`;
- `st.shared`.

This is instruction latency, not interference from co-resident CTAs.

**Why the fused kernel grows with T:** it runs all of its stages on the same SMs at once. At T=8 the slowest of the
32 combine CTAs ends about 1.5 us after the median one, and every down CTA of that stream waits for it. In the
four-kernel route, each stage has the whole GPU to itself.

## Deviations

1. The fused route is **not** the Ada default: the bit-identity bar is met, but it is not faster. The four kernels
   (the old route) stay the dispatch's route on Ada; `Route::Fused` and `kFusedDispatch` keep the fused route
   selectable.
2. `kFusedColumns` = 64: wider batch windows always take the four kernels.
3. `native_quantize_q8_1` (the optional `xq` rows) stays a separate kernel after the read, as before.

## Open problems / what would be needed for a real gain

- **Fusion alone cannot win on the 4090:** the boundaries are nearly free in graphs. A gain has to shorten the stages'
  latency chains. Ideas, with my estimates (not measurements):
  1. **Drop the finish stage (about -1.5 us).** Down CTAs that own 8 rank rows across all 16 K segments (the stream
     route's shape, without repeating the combine) would reduce partials and apply SiLU in-CTA. The up CTAs would then
     quantize the rank vector themselves, as `grouped_up_kernel<..., Latent>` already does bit-identically. The
     cross-CTA rank maximum is order-free (an `atomicMax` on the absolute value's bits, NaNs mapped to 0, gives the
     same scale). Cost: 64 KiB of down weights per CTA, which needs streaming from L2, and per-CTA codes of m x 8 KiB.
  2. **Shorten the down MMA chain.** `m16n8k32 e4m3` is a single instruction but drops small products on sm_89
     (STATUS-fp8 Deviations 1). A faster exact E4M3→f16 path, or an integer route, would shorten it.
- **CONTRACT section 7 says `-j 3`;** the coordinator allowed `-j 4` for this work.
- **Temporary scratch tools,** not committed: the instrumented copy and timeline driver (`instrument.py`, `stamps.cu`),
  the CTA dispatch and barrier microbenchmarks (`dispatch*.cu`), the round microbenchmark (`round.cu`), and the nsys
  graph driver (`graphs.cu`). They are in the session scratchpad.
