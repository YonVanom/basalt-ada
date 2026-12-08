# WS-HCB status: one hc read per window instead of one per token (sm_89)

Branch `worktree-agent-a098dbbffac1be9ed`, on `ada-sm89` (0d03db1). Every change is additive behind `BASALT_ADA`, or in
an Ada-only file (`cmake/ada/hcb.cmake`, `tests/kernels/ada/hc_window_read_parity.cpp`).

**Outcome:** on Ada the A3B decode's hyper-connection reads of an n-token window now go out as one `hc_fp8_mix_read` of
width n instead of n one-token reads, bit-identical. For the 80 layer reads of a verify window (RTX 4090, cold weights as
in decode): **n = 4: 2.42 -> 0.80 ms (-1.62 ms, x0.33); n = 2: 1.35 -> 0.81 ms; n = 8: 4.69 -> 0.77 ms**; n = 1
unchanged (table below). The per-token path stays selectable: `BASALT_HC_WINDOW=token` (read at each call).

## What changed

### `src/models/qwen4exp/kernels/fused_gr.cu` (Ada section before `a3b_read_multi`, and an Ada branch in it)

- `a3b_read_multi` (the A3B entry of `fused_gr_read_multi` for FP8 matrices; the verify window's layer and head reads
  and the MTP drafter's reads at T > 1 come through it) takes the window in chunks of up to `kA3bWindowMaxT` (64)
  tokens; a chunk of 2 or more tokens whose arguments are one window is one `hc_fp8_mix_read` of its width
  (`a3b_fp8_window`), anything else the per-token loop as before (`a3b_fp8_read` a token, in order).
- One window (`a3b_window_ok`), checked on every call:
  - the same `w_norm`, `w_down`, `w_up`, `w_inject` pointers, `apply`, and `eps` bits for every token;
  - every row at `HcFusedArgs`' fixed stride from token 0's: R and R_out (null R_out: R) `t * 4 * 2048`, mixed
    `t * 2048`, and (when used) bo_prev `t * 2048`, inj_prev `t * 4` (apply), inject_out `t * 4` (w_inject); lo and rs
    are not read or written by the FP8 read and are not checked;
  - no output range of the window (R_out, mixed, inject_out when w_inject) meets another output range or an input
    range (R, bo_prev and inj_prev when apply, w_norm, w_inject), except R_out == R (each token's own rows in place).
    The per-token reads run one after another, so a token's outputs could feed a later token's inputs; one read
    cannot reproduce that, so such arguments take the loop. None of the engine's layouts do this (they are disjoint
    buffers), but the check costs nothing.
- Why the bits are the same: the read's bits do not depend on its width (hc_fp8_mix.cu: every width takes the same K
  segments and per-token scales; WS-FP8 / WS-HCS tested width invariance and short == encoded route bit for bit), and
  the window read dispatches like any read (short read to 8 tokens, encoded route past it, `BASALT_HC_READ=old`: encoded
  route). `hc_window_read_parity` checks it directly at the engine's layouts (below).
- `BASALT_HC_WINDOW=token` (getenv at each call, as `BASALT_HC_READ`): the per-token loop for every window. Inside a
  CUDA graph the value at capture time counts.
- `#include "basalt/core/cuda_cc.hpp"` (for `BASALT_ADA`) as the file's last include.

### `src/models/qwen4exp/decode/mtp/forward.cpp` (Ada branch in the final mixer read)

The MTP drafter's final mixer read was `gr_read` row by row for T > 1 (gr.cu: with FP8 rows that is the one-token
`hc_fp8_mix_read`, exactly what `a3b_fp8_read` gives a token). On Ada with FP8 rows and T > 1 it now builds the rows'
`FusedGrArgs` (no pending write, no injection matrix) and calls `fused_gr_read_multi`, i.e. one window read; T = 1 and
non-FP8 matrices keep the loop. Includes `cuda_cc.hpp` (last) and, under `BASALT_ADA`, `hc_fp8_mix.hpp`.

The MTP drafter's attention and MLP reads (T > 1) already call `fused_gr_read_multi`, so they get the window read with
no change; at T = 1 they call `gr_read` / `gr_write` + `gr_read` as before. The DFlash 2 drafter has no
hyper-connection reads (`decode/dflash2.cpp`); its verify windows are the verifier's.

### `gr.cu`, `fused_gr_body.inc`, `decode/verify/*`: not changed

`gr_read` is a one-row entry (its only per-row loops are in its callers: the MTP mixer above, and
`decode/layer.cpp lm_head_mix` per token in `record_head.cpp`'s non-fused head path, which runs only when the head is
not fused: a layer split's last stage or a control vector on the last layer; not changed, outside the owned files).
The verify recorder (`record_layer.cpp gr_read_group`, `record_head.cpp`) already passes the window's rows at the fixed
strides to `fused_gr_read_multi` (checked: `Rt(t) = R_ + t * HC * N`, bo `t * N`, inj `t * HC`, mixed `t * N`; the head's
shared `inject_out` is unused without an injection matrix), so no caller change was needed there.

### Tests: `tests/kernels/ada/hc_window_read_parity.cpp` (new; `cmake/ada/hcb.cmake`, label `ada`)

Through the engine's entry `fused_gr_read_multi` with the active shape set to A3B and FP8 copies registered as
`hc8.cpp` does (codes keyed by their own address). One device arena holds every input and output buffer; both paths
start from the same random contents and every byte of the arena is compared afterwards (outputs, rows past the window,
lo / rs / xn scratch, the head's shared inject pointer, everything a read must not write).
- layouts: verify attention read with and without the pending write, verify MLP read (injection buffers swapped),
  verify head read, MTP attention, MTP MLP, MTP final mixer, and an out-of-place variant;
- widths 1..17, 20, 24, 31, 32, 33, 48, 63, 64, 65, 96, 128, 129 (past 64: chunks, and a lone last token);
- random and adversarial data (zero rows, a spike among tiny values, saturated gates, an infinite block output and its
  NaNs, near-epsilon rows, all-equal rows), two weight sets (one with large codes and scales);
- `BASALT_HC_READ` unset and `=old` (the encoded route; widths 1..4, 7, 8, 9, 16, 33, 64, 65, 129);
- arguments that are not one window and must take the loop: reversed rows, one token with other weights, injection
  chained into the next token's pending injection, mixed rows inside a later token's R, R_out shifted by one token;
  plus a control that one read of the chained layouts does give other bits (so the test would see a wrong window);
- the mixer window against `gr_read` row by row (the code it replaces), T 2..33;
- the recorded graph's node count: a window read's nodes where the arguments are one window, n one-token reads'
  elsewhere (the window path is taken where it should be, and only there);
- 12 layers x (attention read with pending write, MLP read) with their own weights captured in a graph, replayed 3
  times, T 1, 2, 4, 7, 8, 16, both paths.

`--bench`: one verify window's 80 layer reads (the attention read with its pending write, in place) in a graph, per
token and window alternated (ABAB, `--pairs`, default 7), each value the median of `--reps` (21) replays, hot (one
weight set) and cold (24 sets cycled, more than L2), the GPU utilization before each pair.

**Blackwell unchanged:** `fused_gr.cu` (host pass and both sm_120a device passes: the `gcc -E` commands of
`nvcc --dryrun -arch=sm_120a -DBASALT_CUDA_CC=120`) and `mtp/forward.cpp` (host, `-DBASALT_CUDA_CC=120`), base
`ada-sm89` (`git archive`) against this branch, token streams after removing line markers: identical except one hunk
of 63 added tokens per pass, the declarations of `basalt::core` in `cuda_cc.hpp` (`kCudaCC`, `cuda_cc_is_ours`, ...),
which these files did not include before (the same deviation WS-FP8 / WS-TESTS noted for other files). Script:
`bw_pp.py` in the session scratchpad (not committed).

## Tests

RTX 4090, CUDA 13.3; configured as in CONTRACT.md section 7 with ccache, built with `-j 4`.

| test | command | result |
| --- | --- | --- |
| `hc_window_read_parity` (new) | `ctest --test-dir build-clean -R '^hc_window_read_parity$'` | PASS (0 failures), ~40 s: every layout, width, data, weight set, both routes: 0 arena values differ (116 runs a layout, 112 for the non-window layouts; 48 / 44 with `BASALT_HC_READ=old`); controls: one read of the chained layouts differs in 30732 / 4100 / 30732 values (as it must); mixer window vs `gr_read` rows: 0; graph nodes ok (one-token read 3 nodes, 4-token 3, 33-token 4); chains T 1, 2, 4, 7, 8, 16 (3rd replay): 0 |
| `hc_fp8_mix_short_parity`, `hc_fp8_mix_ref_parity`, `hc_fp8_mix_parity`, `hc8_parity_a3b` | in the full run | PASS (the read itself is untouched) |
| full suite, clean build dir | `cmake --build build-clean -j 4` then `ctest --test-dir build-clean --output-on-failure` | **`99% tests passed, 2 tests failed out of 311`** (312 registered, `pdl_order` disabled); the failures are `path_utf8_test` and `loader_test`, the known pre-existing ones (STATUS-tests item 9); 15 skipped as before; `hc_window_read_parity` 36.5 s, `hc_fp8_mix_short_parity`, `hc_fp8_mix_ref_parity`, `hc_fp8_mix_parity`, `hc8_parity_a3b` passed |

Output bits: no output changed. Every comparison is bitwise against the per-token reads the engine ran before.

## Performance

`build-ws/hc_window_read_parity --bench-only --pairs 7` under `flock /tmp/claude-1000/ada-gpu-bench.lock`; us per verify
window (80 layer reads of n tokens), per token (n one-token reads a layer read, `BASALT_HC_WINDOW=token`) and window (one
read); util: the GPU's utilization before the pairs (the desktop and other agents), min..max %.

| n | weights | per token / window | window / window | per token / read | window / read | saved / window | ratio | util |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | hot | 553.0 | 553.0 | 6.91 | 6.91 | 0 | 1.000 | 7..28 |
| 1 | cold | 804.4 | 803.6 | 10.06 | 10.04 | 0.9 | 0.999 | 28..35 |
| 2 | hot | 1102.8 | 567.0 | 13.79 | 7.09 | 535.9 | 0.514 | 30..35 |
| 2 | cold | 1352.3 | 809.7 | 16.90 | 10.12 | 542.6 | 0.599 | 30..47 |
| 3 | hot | 1654.8 | 581.2 | 20.68 | 7.27 | 1073.6 | 0.351 | 46..47 |
| 3 | cold | 1879.0 | 799.6 | 23.49 | 10.00 | 1079.4 | 0.426 | 21..46 |
| 4 | hot | 2166.5 | 583.6 | 27.08 | 7.29 | 1582.9 | 0.269 | 2..46 |
| 4 | cold | 2417.7 | 795.6 | 30.22 | 9.95 | 1622.0 | 0.329 | 2..51 |
| 5 | hot | 2676.6 | 598.0 | 33.46 | 7.48 | 2078.6 | 0.223 | 75..79 |
| 5 | cold | 2921.4 | 785.4 | 36.52 | 9.82 | 2136.0 | 0.269 | 75..79 |
| 6 | hot | 3204.1 | 603.1 | 40.05 | 7.54 | 2601.0 | 0.188 | 26..79 |
| 6 | cold | 3451.9 | 772.1 | 43.15 | 9.65 | 2679.8 | 0.224 | 26..42 |
| 7 | hot | 3750.9 | 611.3 | 46.89 | 7.64 | 3139.6 | 0.163 | 37..50 |
| 7 | cold | 3989.5 | 769.0 | 49.87 | 9.61 | 3220.5 | 0.193 | 23..37 |
| 8 | hot | 4274.2 | 620.5 | 53.43 | 7.76 | 3653.6 | 0.145 | 62..100 |
| 8 | cold | 4688.9 | 770.0 | 58.61 | 9.63 | 3918.8 | 0.164 | 1..62 |

A second run (`--pairs 9`) agreed within 5 % (n = 4 cold 2536.4 / 795.5, n = 8 cold 4518.9 / 770.0; per-token values
move more than window values: the desktop load reached 100 % in some pairs). Sanity: the per-token path's cold window is
about one cold read plus n - 1 hot ones (the window's later tokens find the weights in L2), e.g. n = 4: 10.06 + 3 x 6.9
= 30.8 us a layer read vs 30.2 measured. The window read's hot time matches WS-HCS's width table (T = 4 block hot 7.49
there, 7.29 here); cold is ~0.7 us above it (9.95 vs 9.27) because this bench also cycles the norm and injection
matrices with the weight sets (each layer has its own, as in decode), WS-HCS's bench kept one of each. The window read's
cold time falls slightly with n (9.95 at 4, 9.63 at 8; not investigated).

Effect per verify window (decode, cold): 80 layer reads cost ~0.8 ms at any n <= 8 instead of ~0.8 ms + (n - 1) x 0.55 ms;
plus the head read and, with MTP, the drafter's reads at T > 1, which take the same path. WS-HCS put the hc reads at
~24 % of decode GPU time with per-token reads; at n = 4 they now cost a third of that. No decode-layer microbenchmark
was built (the engine's layer needs a loaded pack; the integrator's end-to-end run gives the real effect).

## The weight prefetch (WS-HCS open problem 2): measured, not implemented

`HcFusedArgs::pf` is ignored by `hc_fp8_mix_read` on Ada (WS-HCS's file) and `FusedGrArgs` has no prefetch field, so
issuing the next read's weights earlier needs a separate prefetch launch from the callers. An experiment (not committed;
the same graph of 80 cold reads, one window of n = 1, 4, 8, a prefetch kernel for the next read's down / up FP8 rows,
norm and injection matrix, 7 pairs) measured, us per read:

| variant | n = 1 | n = 4 | n = 8 |
| --- | --- | --- | --- |
| plain | 9.96 | 9.83 | 9.60 |
| `prefetch.global.L2` kernel in the stream before each read (next read's rows) | 10.60 | 10.43 | 10.87 |
| the same on a forked stream beside the read | 9.92 | 10.02 | 10.48 |
| real loads (`ld.global.cg`) in the stream | 11.47 | 11.34 | 11.60 |
| real loads on a forked stream | 9.74 | 9.64 | 10.28 |
| with a 20 us filler kernel before each read (like the attention / MoE between reads): plain | 29.57 | 29.70 | 29.16 |
| filler, `prefetch.global.L2` forked beside the filler | 28.90 | 28.94 | 28.90 |
| filler, real loads forked | 30.05 | 29.95 | 29.84 |

Two reads ahead gave the same. So: back to back, a concurrent prefetch only competes with the read; with 20 us of other
work between reads a forked L2 prefetch saves ~0.7 us a read (~55 us per 80-read window, about 7 % of the new read
time), far less than the ~2.6 us cold penalty, and the real engine's MoE traffic between reads would compete for the
same DRAM bandwidth. Not worth a new kernel entry point plus a side-stream fork in the verify recorder without an
end-to-end measurement; left as a proposal (Open problems 2).

## Deviations

1. CONTRACT section 7 says `-j 3`; the workstream brief said `-j 4`, used.
2. `fused_gr.cu` and `mtp/forward.cpp` now include `cuda_cc.hpp` (needed for `BASALT_ADA`): in a Blackwell build they
   preprocess to the old code plus that header's declarations (see "Blackwell unchanged").
3. `mtp/forward.cpp`'s mixer branch is an Ada branch in a caller whose loop called `gr_read`, not a change to `gr.cu`
   (`gr_read` takes one row; the window is the caller's).

## Open problems / proposals

1. The integrator's end-to-end gates (greedy identity drafting on / off, ppl_gate, served task) with the window path
   (default) and `BASALT_HC_WINDOW=token`; then the switch can go.
2. Prefetch: if wanted, a small Ada entry (e.g. `fused_gr_prefetch(next w_down, w_up, w_norm, w_inject)`) launched on
   the verify recorder's side stream at the start of each layer's attention / MoE, joined before the read; expected
   gain at most ~55 us per window (measured above in isolation). Needs an engine-level measurement.
3. The non-fused verify head (`record_head.cpp`, `lm_head_mix` per token: a layer split's last stage or a control
   vector on the last layer) still reads per token through `gr_read`; one read a token, rare configurations; would
   need a change in `decode/layer.cpp` / `record_head.cpp`.
4. The hc_fp8 scratch has two slots used round robin by every read on a device (`hc_fp8_mix.cu`); window reads use one
   slot per window instead of one per token. That matters only if reads ran concurrently on two streams, which they
   do not in the paths changed here (all on the recorder's / drafter's main stream), and was so before.
