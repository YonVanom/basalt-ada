# WS-ATTN status: prompt attention at long context (Ada, sm_89)

Branch `worktree-agent-a4bdb0e7fe3fa1312`, based on `ada-sm89` at 7ff2874 (it has since moved to 3ccc38f; not rebased). Built with the contract's configure command
(`build-ws`, ccache launchers). Timings on the RTX 4090 under `flock /tmp/claude-1000/ada-gpu-bench.lock`.

## 1. Analysis (before optimising)

### What the kernels compute

One QSA layer of a prompt chunk (Qwen4-35B-A3B: 10 such layers, 16 query heads over 2 KV heads of 256, int8 KV in
pages of 4 cells, an indexer of 4 heads x 128 that pools a key per 4-cell block):

- `block_scores_bf16_kernel` (qsa_select.cu): every query against every completed pooled block, BF16 MMA, relu per
  indexer head, summed: `n_q x n_blocks x 1,024` FLOP, written as an FP32 row per query (`n_blocks x 4` bytes).
- `partition_kernel` + `merge_kernel` (qsa_topk_part.cu): the exact top 513 blocks of each row (radix select over
  4,096-block partitions, then merges), emitted as the query's 2,051 cells, ascending.
- `union_kernel` (qsa_prompt_union.cu): for each tile of 8 adjacent queries, the union of their selected blocks with a
  membership byte per cell. A tile whose union passes 1,280 blocks is marked for split-D.
- `union_attn_kernel`: one CTA per (tile, KV head), walks the union once for the 8 queries (K and V staged once).
- `split_d_kernel`: one CTA per (query, KV head) for the queries of the wide tiles: 8 warps = 4 sequence warps (16
  keys of every 64-key stage each, an online softmax each) x 2 D warps (a half of the head dimension each); int8 codes
  staged with cp.async, decoded to an FP16 tile in shared memory, QK = K Q^T and PV = V^T P as m16n8k16 FP16 MMAs with
  FP32 accumulation (the 8 query heads of a KV head are the MMA's N), the four sequence states merged at the end, the
  gate and the o-projection's int8 row image in the epilogue.

### Measurements (`qsa_attn_bench`, 16,384-query chunk at the end of the context)

Selections: `random` = the real selector on random indexer data (neighbours share little but the recent tail);
`drift` = a recent window of 64 blocks plus 449 older blocks of which a fraction is replaced per query; `local` = the
513 most recent blocks. Per chunk, before any change:

| ctx | block_scores | topk_part | attn, random | attn, drift 30% | attn, drift 3% | attn, local |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32k | 1.07 ms | 1.33 ms | 15.5 ms (all split-D) | | | 6.5 ms (all union) |
| 128k | 4.67 ms | 3.87 ms | 15.5 ms (all split-D) | 16.3 ms (all split-D) | 7.5 ms (all union) | 6.5 ms |
| 512k | | | 25.6 ms | 16.9 ms | | |
| 1M | | | 32.6 ms | 17.3 ms | | |

- The engine's profile (202k prompt, 15.5k-token chunks): split_d 14.5 ms a call and union_attn 0.8 ms, i.e. nearly every
  tile is past the union cap at long context. The bench's split-D-only cases (15.5 ms for 16k queries) match it, so the
  real selections behave like `random` / `drift 30%` here, not like `local`.
- split-D's time does not depend on the context up to 128k (everything in the 72 MB L2), and grows past it only when
  neighbours share nothing (`random` 512k / 1M: the gathers go to DRAM).
- The selection grows linearly with the context (every query scores every block): at 128k it is already half the
  attention's time, at 1M it would dominate (block_scores is at ~118 TFLOP/s, ~70% of the 4090's 165 TFLOP/s for
  BF16 MMA with FP32 accumulation; its 2.1 GB score rows at 128k go through DRAM between the scorer and the select).

### Why split_d costs 15 ms a chunk on the 4090

- Work: 16 heads x 2,048 keys x 256 x 4 FLOP = 33.5 MFLOP a query, 550 GFLOP a chunk: 3.3 ms at the 4090's 165
  TFLOP/s (FP16 MMA, FP32 accumulate). Instruction issue (the int8 -> FP16 decode is most of it) is a similar ~3 ms.
- Data: each (query, KV head) gathers 2,048 rows of K and V codes, 1 MiB: 32 GiB a chunk from the L2.
  A gather microbenchmark (256-byte rows, cp.async 16 B, the same pattern) reaches 4.8 TB/s from the 4090's L2 when the
  footprint fits it (2.0 TB/s at 128 MiB, 1.1 TB/s at 512 MiB), and 4.5 TB/s already with 32 KiB in flight per SM.
  So the L2 floor of split_d's traffic is ~7 ms; it reaches 2.2 TB/s.
- Experiments on the kernel itself (128k, every tile split-D): without its K/V loads it takes 8.4 ms; without its
  decode and MMAs (loads, syncs and softmax kept) 15.6 ms, the full time. So the loads set the time.
- The cause was found only after the rewrite below did not help at first: **static shared memory**. split_d (like
  the rewrite) declares static `__shared__` variables in its epilogue (`rowq_last`'s flag, `block_amax`'s 8 floats).
  The static block comes first, so the 48.5 KiB dynamic block starts at an offset that is not a multiple of 128 bytes,
  and every 128-byte row segment the kernel's cp.async writes straddles two shared-memory lines. On the 4090 that
  halves the fill rate: a replica of the load loop runs 7.7 ms a chunk, the same loop with one static `int` added
  15.6 ms (same occupancy, two CTAs an SM, each CTA twice as long). A stand-alone copy with large static arrays is not
  affected; it is the 16-byte-aligned-but-not-128 dynamic base. (`__align__(128)` on the extern declaration did not
  move it.)
- With the loads at full rate the rewrite becomes issue-bound: ~890 SASS instructions a warp a stage, mostly the
  int8 -> FP16 decode of each MMA fragment; without loads it takes 10.0 ms, with them 10.0 ms (overlapped).
- Nsight Compute could not be used (no access to the GPU performance counters for this user); the analysis rests on
  the timings above.

## 2. What changed

- `src/models/qwen4exp/kernels/qsa_prompt_union_ada.inc` (new; compiled only in an sm_89 build, included by
  qsa_prompt_union.cu inside its anonymous namespace): `split_ada_kernel<GATE, BF>`, split_d_kernel<true, GATE, BF>
  (INT8 KV) restructured, bit for bit its results:
  - the codes are never decoded into a shared FP16 tile: each MMA fragment is read as bytes from the staged codes
    (16-byte chunks XOR-swizzled by row, conflict-free) and decoded in registers by split_d's own FP16 operations
    (`^ 0x80`, byte into a half's mantissa, `- 1152`, `* scale` per 64 dims);
  - each warp stages only its 16 keys' half rows (K and V codes, their scales) and keeps the next stage's K in flight
    from the end of its QK and the next V from the end of its PV; the only barriers in the stage loop are the pair's
    two around the exchange of partial logits;
  - a query's rows (cells through the page table) are resolved once at the start; past the selection the copies
    zero-fill through cp.async's source size (no branch);
  - no static shared memory (the epilogue's flag and amax live in the dynamic block; `rowq_last`'s logic inlined);
  - unchanged: warp roles (4 sequence warps x 2 D warps), every MMA with operands in the same fragment layout and
    order, the sum of the two D halves' logits, masking, the online softmax, the merge of the four sequence states,
    the gate and the int8 row image (split_d's text), one KV head at a time over the grid.
  - 46 KiB of shared memory, 128 registers, two CTAs an SM.
- `src/models/qwen4exp/kernels/qsa_prompt_union.cu`: under `#if BASALT_CUDA_CC == 89` only: the include, the
  dispatch (`launch_split_ada`; FP16 KV keeps split_d) and the new kernel's opt-in in `qsa_prompt_union_warm`.
  `BASALT_QSA_ADA_ATTN=old` (read at each call) runs split_d, for comparison. union_kernel, union_attn_kernel and
  split_d are untouched. Blackwell: `nvcc -E -Xcompiler -P -arch=sm_120a -DBASALT_CUDA_CC=120` of the file at 7ff2874
  and at HEAD, host pass and with `-D__CUDA_ARCH__=1200`, are byte-identical.
- `tests/kernels/ada/qsa_union_ada_parity.cpp` (new; ctest `qsa_union_ada_parity`, `qsa_union_ada_parity_allsplit`,
  label `ada`). There was no test of the union path before. Int8 KV in shuffled pages of 4, 16 query heads over 2 KV
  heads; tiles alternating between shared and independent selections (union and split-D in one call), at 40k, 9k with
  an odd tail, the 2,100-cell identity edge and 1,500 cells. Checks: BF16 gated rows, int8 codes and row scales
  bitwise old vs new; FP32 rows bitwise old vs new; FP32 rows vs FP64 within 1.5e-3 of the output scale (the
  tensor-core bound of `qsa_prompt_attn_parity`); call independence (sub-batches on the 8-query tile grid; with
  `BASALT_QSA_UNION_CAP=1` every tile is split-D and any offset and batches of one are checked).
- `tests/kernels/ada/qsa_attn_bench.cpp` (new, not a test) and `cmake/ada/attn.cmake`.

## 3. Tests

| Command | Result |
| --- | --- |
| `build-ws/qsa_union_ada_parity` | 4 x PASS, "FAILURES: 0": bitwise old in all outputs; vs FP64 0.00055-0.00078 of scale (bound 1.5e-3); call-independent |
| `build-ws/qsa_union_ada_parity allsplit` | 4 x PASS, "FAILURES: 0" |
| `ctest --test-dir build-ws -R qsa_prompt_attn_parity` (in the full run) | Passed (23 s) |
| `ctest --test-dir build-ws` | `99% tests passed, 3 tests failed out of 308` (pdl_order disabled) |

The three failures: `path_utf8_test` and `loader_test` fail the same way at the pre-port base (STATUS-integration.md).
`gdn_window_steps_test` fails in this build and passes when built from today's `ada-sm89` (3ccc38f, "gdn_window_steps_test
runs its kernels on a blocking stream", which landed after this branch's base); it does not touch the QSA kernels.

## 4. Timings (RTX 4090, `qsa_attn_bench <ctx> 16384 7 random,drift,local attn 0.3`, median of 7, under the lock)

Whole union call (union_kernel + union_attn + split-D) for one layer and one 16,384-query chunk, old (split_d) vs new
(split_ada), interleaved in one process:

| ctx | random (all split-D) | drift 30% (split-D) | local (all union) |
| ---: | ---: | ---: | ---: |
| 32k | 17.68 -> 9.92 ms (1.78x) | 15.56 -> 12.98 ms (1.20x, 1/3 of tiles split-D) | 7.16 -> 7.30 ms |
| 128k | 17.03 -> 9.79 ms (1.74x) | 17.12 -> 9.10 ms (1.88x) | 7.89 -> 7.55 ms |
| 512k | 28.89 -> 30.47 ms (0.95x) | 18.52 -> 10.18 ms (1.82x) | 6.74 -> 6.86 ms |
| 1M | 36.38 -> 36.82 ms (0.99x) | 19.90 -> 11.46 ms (1.74x) | 6.90 -> 7.13 ms |

The split kernel alone (nsys, 128k, drift 30%): split_d 18.5 ms, split_ada 9.9 ms a call. union_attn and union_kernel
are unchanged (the `local` column moves only by noise). `random` at 512k / 1M: neighbours share nothing and the
gathers come from DRAM (512 MiB-1 GiB of KV a layer); both kernels are DRAM-bound there. The engine's profile
(split_d ~ 14.5 ms a 15.5k chunk at 200k with nearly every tile split-D) matches the split-D columns at <= 128k, where
the new kernel takes ~55% of the time. The whole prompt attention a chunk (selection + union call):

| ctx | block_scores_bf16 | topk_part | attention old -> new (drift 30%) |
| ---: | ---: | ---: | ---: |
| 32k | 1.07 ms | 1.35 ms | 15.6 -> 13.0 ms |
| 128k | 4.63 ms | 3.89 ms | 17.1 -> 9.1 ms |
| 512k | 19.8 ms | 16.3 ms | 18.5 -> 10.2 ms |
| 1M | 45.0 ms | 34.1 ms | 19.9 -> 11.5 ms |

## 5. Bits, deviations

- No output bit changed: split_ada's rows, int8 codes and scales equal split_d's in every test and bench case.
- Build parallelism: `-j 4` as the coordinator's brief said (the contract file says `-j 3`).
- The rewrite was first committed as opt-in while the GPU was lent out (104b6e1); the default flipped once the parity
  test passed (460917c).

## 6. Open

- The selection grows with the context and dominates from 512k (45 + 34 ms a chunk at 1M against 11.5 ms of
  attention): block_scores reads every pooled key per 32-query tile and writes FP32 score rows (17 GB a chunk at 1M),
  which partition_kernel reads back from DRAM. `qsa.cpp` sizes its windows for the 5090's L2 (`kWindowScoreBytes`
  24 MiB; at long context it falls back to `sel_batch` queries). A fused score + per-partition select (the
  candidates partition_kernel keeps are 4x smaller than the rows), or windows small enough for the rows to stay in the
  4090's L2, needs a change in `src/models/qwen4exp/prefill/qsa.cpp` (not a WS-ATTN file): proposed, not made. Left
  unchanged: block_scores runs at ~60-70% of the BF16-MMA peak, partition_kernel at ~0.7 TB/s of DRAM.
- split_ada is now issue-bound on the per-fragment int8 decode (~890 instructions a warp a stage). Sharing the decode
  across queries needs a shared FP16 tile (the union kernel's approach) or a different summation order; not attempted.
- union_attn_kernel was not changed: a variant without its static flag gave no gain (one CTA an SM).
- split_d itself (kept as the `old` path) still has the static-shared-memory penalty, as do any other Ada kernels
  that mix static and large dynamic shared memory with 128-byte cp.async rows; worth a check elsewhere in the port.
