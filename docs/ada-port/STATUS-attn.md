# WS-ATTN status: prompt attention at long context (Ada, sm_89)

Branch `worktree-agent-a4bdb0e7fe3fa1312`, based on `ada-sm89` at 7ff2874. Built with the contract's configure command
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
  decode and MMAs (loads, syncs and softmax kept) 15.6 ms, the full time. The kernel is bound by its load pipeline,
  not by arithmetic: each sequence-warp pair has a single 4 KiB load in flight (K, wait, V, wait, next K), the pair
  syncs three times a stage around the shared FP16 tile, and two CTAs an SM (48.5 KiB each: the FP16 tile is twice
  the codes) give 8 such pairs an SM.
- Nsight Compute could not be used (no access to the GPU performance counters for this user); the analysis rests on
  the timings above.

### Plan

1. split-D (the 15.6% of the 200k prompt): keep every operation and its order (bitwise), remove the FP16 tile
   (decode each MMA fragment in registers from the staged codes), let every warp stage only its own half rows, and keep
   each warp's next K and next V in flight across the stage: target the L2 floor (~7-8 ms a chunk).
2. Then the union path and the selection where the measurements show room.

## 2. Work so far (interrupted: the GPU was taken for interactive use before the new kernel's first run)

- `src/models/qwen4exp/kernels/qsa_prompt_union_ada.inc` (new, compiled in an sm_89 build only): `split_ada_kernel`,
  split_d's INT8-KV kernel restructured as planned in section 1 (fragments decoded in registers from swizzled codes,
  per-warp half-row staging, the next K and V in flight across a stage, one pair barrier a stage, 41 KiB a CTA,
  128 registers, two CTAs an SM). Its arithmetic is split_d's operation for operation (the epilogue is split_d's
  text); it is meant to be bitwise.
- `src/models/qwen4exp/kernels/qsa_prompt_union.cu`: under `#if BASALT_CUDA_CC == 89`, the include and the dispatch
  (`launch_split_ada`; FP16 KV keeps split_d), and the kernel's opt-in in `qsa_prompt_union_warm`. The Blackwell
  branch keeps its text: `nvcc -E -Xcompiler -P -arch=sm_120a -DBASALT_CUDA_CC=120` of the file at 7ff2874 and now,
  host pass and with `-D__CUDA_ARCH__=1200`, are byte-identical.
- Selection: `BASALT_QSA_ADA_ATTN=new` takes split_ada_kernel, unset or `old` split_d. **The default is still split_d**:
  the new kernel has been built but not yet run (no GPU access since it was written). Once
  `qsa_union_ada_parity` passes on the 4090, the default flips (one line, `ada_attn_old()`).
- `tests/kernels/ada/qsa_union_ada_parity.cpp` (new, ctest `qsa_union_ada_parity` and `qsa_union_ada_parity_allsplit`,
  label `ada`): there was no test of the union path at all. It checks the BF16 gated call (FP16 rows, int8 codes and
  row scales) and the FP32 call bitwise old vs new, the FP32 rows against FP64 within the 1.5e-3-of-scale bound of
  `qsa_prompt_attn_parity`, and call independence (sub-batches on the tile grid; with `BASALT_QSA_UNION_CAP=1` at any
  offset and batches of one), at 40k (union and split-D tiles in one call), 9k with an odd tail, the 2,100-cell
  identity edge and 1,500 cells. Built, not yet run.
- `tests/kernels/ada/qsa_attn_bench.cpp` + `cmake/ada/attn.cmake`: the microbenchmark of section 1.

## Open

- Run `qsa_union_ada_parity` (both entries), `qsa_prompt_attn_parity`, the bench at 32k / 128k / 512k / 1M, then flip
  the default and run the full ctest.
- The selection (block_scores_bf16 + topk_part) grows with the context and dominates at 512k / 1M. block_scores runs
  at ~70% of the 4090's BF16-MMA peak; between it and the select the FP32 score rows (2.1 GB a chunk at 128k) go
  through DRAM because `qsa.cpp` sizes its windows for the 5090's 96 MB L2 (`kWindowScoreBytes` 24 MiB, which at long
  context falls back to `sel_batch` = 4,096 queries). Windows small enough to keep the rows in the 4090's L2, or a
  fused score + select, need a change in `src/models/qwen4exp/prefill/qsa.cpp` (outside WS-ATTN's files): proposed,
  not made.
