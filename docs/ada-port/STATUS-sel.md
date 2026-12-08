# WS-SEL status: token selection at long context (Ada, sm_89)

Branch `worktree-agent-a379cc16ad3086576`, based on `ada-sm89` at 1610a31. Built with the contract's configure command
(`build-ws`, ccache launchers, `-j 4`); the test suite was run on a clean build directory (`build-clean`). Timings on
the RTX 4090 under `flock /tmp/claude-1000/ada-gpu-bench.lock`.

## 1. Analysis (before changing anything)

What the prompt path does per QSA layer and chunk (`src/models/qwen4exp/prefill/qsa.cpp`): in windows of queries,
`qsa_block_scores_bf16` writes each query's FP32 score row (one score per complete 4-cell block, `n_bid` of them) and
`qsa_block_topk_part` selects the 513 best blocks (512 at some tails) of each row: a radix select per 4,096-block
partition (`partition_kernel`, its 513 best of each partition to a candidate scratch), then merges of 16 candidate
lists per CTA (`merge_kernel`), then the cells of the kept blocks in ascending order. The window: `qsa.cpp` sizes it so
a window's rows fit 24 MiB (the 5090's L2); past ~24k blocks of context that gives no rows at all and it falls back
to `sel_batch` rows (256 .. 4,096, as the region holds) at the full `max_blocks` stride.

Measured with `qsa_attn_bench` (one layer, 16,384-query chunk at the end of the context, random keys and queries),
the window forced with a new `QSA_BENCH_WIN`:

| ctx | window | block_scores_bf16 | topk_part |
| ---: | ---: | ---: | ---: |
| 1M | 32 (rows 32 MB: in L2) | 104.3 ms | 35.2 ms |
| 1M | 128 | 64.8 ms | 35.3 ms |
| 1M | 512 (the bench's default) | 44.6 ms | 33.8 ms |
| 128k | 64 | 8.7 ms | 6.0 ms |
| 128k | 256 (rows 32 MB) | 5.9 ms | 3.3 ms |
| 128k | 4096 | 4.7 ms | 3.9 ms |

- The L2-window idea of STATUS-attn.md does not hold: the partitioned select is not bound by the DRAM round trip of
  the rows. With the rows in L2 it is as slow (35 ms at 1M); it is bound by its own work: one 4,096-key radix select
  per (query, partition), 64 of them a query at 1M plus the merges (nsys at 1M per chunk: partition_kernel 25.3 ms,
  merges 5.7 + 2.8 ms). At 32k it reads its rows at only 0.4 TB/s.
- Small windows ruin the scorer: every window reads every pooled key (134 MB at 1M, more than the L2), so its key
  traffic grows as the window shrinks (104 ms at 32 rows).
- The scorer itself runs at ~100 TFLOP/s at every context (16,384 x mean n_bid x 1,024 FLOP: 4.3 TFLOP a chunk at 1M
  in 44 ms), ~60% of the 4090's BF16-MMA rate (165 TFLOP/s with FP32 accumulation); disabling its loads and stores in
  an experiment showed ~146 TFLOP/s for MMAs and epilogue alone, so key staging and the epilogue cost about as much as
  the MMAs' shortfall.

So the measured choice was: a cheaper exact selection (the select is 43% of the selection at 1M and does far more
work than needed: 64 x 513 candidates per query to keep 513) and a faster scorer. Windows sized for the L2: rejected.

## 2. What changed

### The selection through group maxima (exact, the same ids)

- The scorer also writes, per query, the largest score of every 8-block group (`g8`) and every 64-block group (`g64`,
  one key stage), as order bits, for every group with at least one of the query's complete blocks.
- A group's key is (largest score's order bits, complement of the group index): unique, ties to the lower group as a
  block's ties go to the lower block. The K groups with the largest keys contain every one of the query's K best blocks:
  for a block x in another group gx, each of the K groups g above gx has a block y_g with the group's largest score,
  >= gx's largest score >= x's score, and when equal g lies below gx so y_g lies below x; either way y_g's block key
  beats x's, K distinct blocks. The same argument one level up (the K best 8-block groups lie in the K best 64-block
  groups).
- `group_select_kernel` (one CTA per query): the K best 64-block groups (up to 4,352 keys), the K best 8-block groups
  in them (<= 8 K = 4,104 keys), the K best blocks in those (<= 4,104 keys, their scores read from the row). A query
  starts at the lowest level whose whole set fits 4,352 keys (<= 4,352 blocks: the blocks directly; <= 34,816: the
  8-block groups). Each level: the exact select of `qsa_topk_part.cu` (`select_topk_fast` / `select_topk`, its own copy
  without the 16-item limit) gives the K-th best key tau; every key >= tau is kept (keys are unique: exactly K), and
  the kept keys are compacted in index order (ballots and one scan), so the next level's candidates are ascending again
  and the kept blocks come out ascending: their cells are written exactly as `emit_cells` writes them (the K-th best
  block gives its first `last_cells` cells, the tail block's cells close the row), with no sort.
- Reads per query: three selects of <= 4,352 keys and 513 x 8 scores, instead of a select per 4,096 blocks of the
  context plus merges. Up to 278,528 blocks (1,114,112 cells, `kQsaGroupsMaxBlocks`); a longer chunk keeps the old path.

### The scorer (`block_scores_bf16_groups_kernel`, the same scores bit for bit)

- Same grid, tiles (32 queries) and 64-block key stages as `block_scores_bf16_kernel`; the same BF16 rounding of keys and
  queries (`cvt.rn.bf16x2`), the same m16n8k16 BF16 MMAs over the same eight k steps into an FP32 accumulator from zero,
  relu per head, heads summed as (h0 + h1) + (h2 + h3).
- The MMA's operands are swapped: keys are the A operand (16 blocks a tile, by `ldmatrix.x4`: 32 instructions a warp a
  stage instead of 128 32-bit shared loads), the queries' heads the B operand (2 queries x 4 heads, in registers). A
  thread then holds two heads of one query, relu(h0) + relu(h1), and its neighbour lane relu(h2) + relu(h3): one
  shuffle adds them (16 shuffles a warp a stage instead of 64; addition commutes, so both lanes get the same bits).
  That the tensor core sums a k step the same way whichever operand a value comes from is not documented by NVIDIA;
  `qsa_sel_ada_parity` compares every score of every case bit for bit (all equal).
- The group maxima: a lane holds its query's 8 groups of the stage; a reduce-and-scatter over the 8 lanes of the query
  (7 shuffles) leaves lane g with group g, 3 more give the 64-block maximum. Scores are >= 0 and never NaN after the
  relu, so the largest value has the largest order bits (-0 and +0 map to the same bits).
- `qsa_pooled_bf16` rounds the pooled keys to BF16 once per layer and chunk (the scorer's own conversion; 64 MB at 1M,
  ~0.2 ms), and the scorer then stages BF16 rows with `cp.async` (zero-filled past the tile's last block, the zero keys
  of the FP32 staging), without registers or conversions. No static shared memory in the kernel (the tile's maximum
  `n_bid` lives behind the key stages in the dynamic block). 126 registers, no spills, two CTAs an SM.

### Files

- `src/models/qwen4exp/kernels/qsa_select_ada.inc` (new, sm_89 only, included by `qsa_select.cu` in its anonymous
  namespace): `block_scores_bf16_groups_kernel<BK>` (BK: BF16 key copy, else FP32 keys staged as before),
  `pooled_bf16_kernel`.
- `src/models/qwen4exp/kernels/qsa_topk_part_ada.inc` (new, sm_89 only, included by `qsa_topk_part.cu` in its
  anonymous namespace): `select_topk_fast_ada`, `group_select_kernel` (256 threads, 80 registers, 3 CTAs an SM).
- `src/models/qwen4exp/kernels/qsa_select.cu`, `qsa_topk_part.cu`: under `#if BASALT_CUDA_CC == 89` only, the includes
  and the host entry points `qsa_block_groups_bytes`, `qsa_pooled_bf16_bytes`, `qsa_pooled_bf16`,
  `qsa_block_scores_bf16_groups`, `qsa_block_topk_groups`.
- `include/basalt/models/qwen4exp/kernels/qsa_select.hpp`: their declarations and `kQsaGroupsMaxBlocks`, under
  `#if BASALT_CUDA_CC == 89` (additive; the existing declarations are unchanged).
- `src/models/qwen4exp/prefill/qsa.cpp`, under `#if BASALT_ADA` only: before the existing window loop, the new path.
  The scores scratch (`m.sel_scores`, `sel_batch x max_blocks` floats, no new allocation) holds the BF16 key copy, then a
  window's rows (stride: the chunk's last `n_bid` + 2 rounded up to 64) and group maxima; the window is as many
  multiples of 32 queries as that holds, at most the chunk (the rows are read only where the groups lead, so large
  windows cost nothing in the select and save the scorer key reads). If it cannot run (another geometry, a scratch of
  fewer than 32 rows, a chunk past 1,114,112 cells, `BASALT_QSA_ADA_SEL=old`), the existing code runs unchanged; the
  switch is read at each call. The old code is wrapped, not edited (`if (!ada_sel) {` / `}` under `#if BASALT_ADA`).
- `tests/kernels/ada/qsa_sel_ada_parity.cpp` (new; ctest `qsa_sel_ada_parity`, label `ada`), `cmake/ada/sel.cmake`.
- `tests/kernels/ada/qsa_attn_bench.cpp`: the select part times old and new alternately in the same windows and
  compares their ids; `QSA_BENCH_WIN` forces the window, `BASALT_BENCH_K16=0` the FP32 key staging.

Blackwell: `nvcc -E -Xcompiler -P -x cu -arch=sm_120a -DBASALT_CUDA_CC=120` of `qsa_select.cu`, `qsa_topk_part.cu` and
`qsa.cpp` (which includes `qsa_select.hpp`), host pass and with `-D__CUDA_ARCH__=1200`, from the tree at `ada-sm89`
(1610a31) and from HEAD: byte-identical, all six (the same command with `BASALT_CUDA_CC=89` differs, as it should).

## 3. Tests

| Command | Result |
| --- | --- |
| `build-ws/qsa_sel_ada_parity` (ctest `qsa_sel_ada_parity`) | 49 cases PASS, "FAILURES: 0" (19 s) |
| `build-ws/qsa_sel_ada_parity quick` | PASS, "FAILURES: 0" |
| `qsa_attn_bench ... select` (every A/B run below) | "ids of 0 queries differ" in every run |
| `ctest --test-dir build-clean` (clean build directory) | `99% tests passed, 2 tests failed out of 309` (pdl_order disabled); see section 6 |

`qsa_sel_ada_parity`, per case (a chunk of T consecutive queries ending at a context, the engine's shapes: 4 indexer
heads of 128, 4-cell blocks, top 2,048 cells, cap 2,052):
- the old path (`qsa_block_scores_bf16` + `qsa_block_topk_part`, whole chunk) against the new one in windows of another
  size and row stride (32 .. 4,096 queries, odd remainders), with keys staged from FP32 and from the BF16 copy, pooled
  key strides 128 and 256;
- all `cap` id slots of every query from a common sentinel: new == old, and old == `qsa_block_topk_ref` (the
  single-CTA reference kernel) on the same scores;
- every score below each query's `n_bid`: bitwise new == old;
- every group maximum against the host's maximum of the old rows (where the host check is affordable);
- data: random normal; mostly-negative queries (many scores exactly 0: ties broken by the index only); keys repeated in
  runs of 13 (exact ties of nonzero scores); every key the same (every score equal); a recency-biased pattern; chunks
  from position 0 (identity selections, then the first real ones); contexts across each level's edge (4,352 blocks,
  8 x 4,352 blocks), 40k with a 4,097-query chunk, 256k, 512k and 1M (1,048,576 cells: level 2).
- Mutation checks (made by hand, then reverted): group keys tied to the higher index instead of the lower, and the
  scorer leaving out each query's last block from its group maximum: both FAIL.

## 4. Timings (RTX 4090)

`qsa_attn_bench <ctx> 16384 1 drift select`, one process per pair (warm-up of both, then old then new), 7 pairs per
context alternating, the median of each; `nvidia-smi` utilization (%) and memory (MiB) sampled before each pair.
Per chunk of 16,384 queries for one QSA layer (Qwen4-35B-A3B has 10), the bench's windows for both paths (4,096 /
4,096 / 1,024 / 512 queries: the old path's; the engine gives the new path larger ones):

| ctx | old: scores + topk_part | new: keys + scores + topk_groups | speed-up | GPU load before the pairs |
| ---: | ---: | ---: | ---: | --- |
| 32k | 1.059 + 1.338 = **2.402 ms** | 0.834 + 0.841 = **1.677 ms** | 1.43x | 23 16 16 5 5 9 39 % |
| 128k | 4.779 + 3.929 = **8.710 ms** | 3.814 + 1.176 = **4.988 ms** | 1.75x | 39 2 2 16 6 6 10 % |
| 512k | 19.874 + 16.283 = **36.136 ms** | 15.771 + 2.120 = **17.825 ms** | 2.03x | 42 57 57 38 39 23 34 % |
| 1M | 44.454 + 33.752 = **78.184 ms** | 34.046 + 2.700 = **36.772 ms** | 2.13x | 40 97 58 2 2 2 33 % |

(The new "scores" column includes `qsa_pooled_bf16`.) Run-to-run spread within a context is below 2% for both paths
(the raw pairs are in the A/B log below). At 1M the selection of one 16k chunk falls from 78 ms to 37 ms a layer, from
~0.78 s to ~0.37 s for the 10 layers; over a whole 1M-token prompt (64 chunks of rising context) roughly 25 s -> 12 s.

Steps along the way (same bench, single runs): the select alone went from 33.8 to 4.0 ms at 1M with the first group
select (sorting the kept blocks) and to 2.7 ms after the ordered compaction and three CTAs an SM; the scorer with group
maxima cost +40% in its first form (64-bit keys, per-group shuffles), +0-5% with 32-bit maxima and a reduce-and-scatter,
-15% with the operands swapped, and -10% more with the BF16 key copy.

Raw A/B log (ctx, pair, load %/MiB, old total (scores topk), new total (scores topk), queries whose ids differ):

```
32768 1 load=23,1025 old=2.417 (1.067 1.350) new=1.698 (0.851 0.847) differ=0
32768 2 load=16,1025 old=2.402 (1.059 1.343) new=1.677 (0.834 0.842) differ=0
32768 3 load=16,1025 old=2.377 (1.045 1.332) new=1.656 (0.827 0.830) differ=0
32768 4 load=5,1025 old=2.364 (1.043 1.321) new=1.657 (0.825 0.832) differ=0
32768 5 load=5,1025 old=2.374 (1.045 1.329) new=1.653 (0.821 0.832) differ=0
32768 6 load=9,1024 old=2.406 (1.068 1.338) new=1.698 (0.851 0.846) differ=0
32768 7 load=39,1024 old=2.402 (1.064 1.338) new=1.684 (0.843 0.841) differ=0
131072 1 load=39,1025 old=8.716 (4.770 3.947) new=4.988 (3.821 1.167) differ=0
131072 2 load=2,1025 old=8.687 (4.752 3.935) new=4.961 (3.785 1.176) differ=0
131072 3 load=2,1025 old=8.675 (4.779 3.896) new=4.989 (3.820 1.169) differ=0
131072 4 load=16,1025 old=8.710 (4.794 3.916) new=5.023 (3.838 1.186) differ=0
131072 5 load=6,1025 old=8.718 (4.789 3.929) new=4.990 (3.814 1.176) differ=0
131072 6 load=6,1035 old=8.682 (4.773 3.910) new=4.967 (3.798 1.169) differ=0
131072 7 load=10,1577 old=8.736 (4.791 3.945) new=4.965 (3.783 1.182) differ=0
524288 1 load=42,1569 old=36.269 (19.982 16.287) new=17.759 (15.690 2.070) differ=0
524288 2 load=57,1559 old=36.066 (19.773 16.293) new=17.758 (15.694 2.065) differ=0
524288 3 load=57,1557 old=36.107 (19.828 16.279) new=17.916 (15.796 2.120) differ=0
524288 4 load=38,1557 old=36.037 (19.793 16.244) new=18.083 (15.810 2.272) differ=0
524288 5 load=39,1557 old=36.136 (19.874 16.263) new=17.825 (15.697 2.128) differ=0
524288 6 load=23,1551 old=36.183 (19.898 16.285) new=17.808 (15.771 2.037) differ=0
524288 7 load=34,1558 old=36.165 (19.882 16.283) new=18.023 (15.793 2.230) differ=0
1048576 1 load=40,1578 old=78.184 (44.432 33.752) new=36.772 (34.038 2.734) differ=0
1048576 2 load=97,1031 old=77.764 (43.865 33.899) new=36.725 (34.025 2.700) differ=0
1048576 3 load=58,1029 old=78.257 (44.567 33.690) new=36.732 (34.046 2.686) differ=0
1048576 4 load=2,1029 old=78.153 (44.454 33.698) new=37.019 (34.267 2.752) differ=0
1048576 5 load=2,1029 old=78.840 (45.036 33.804) new=36.744 (34.007 2.737) differ=0
1048576 6 load=2,1029 old=78.383 (44.618 33.765) new=36.903 (34.220 2.683) differ=0
1048576 7 load=33,1029 old=78.076 (44.325 33.751) new=36.943 (34.243 2.700) differ=0
```

## 5. Bits, deviations

- No output bit changed: the selected cells (ids, order, ties) equal the old path's in every test and bench case, and
  the score rows are bitwise the old scorer's. Downstream (attention, everything after) reads only the ids.
- Not run end to end (the contract forbids the engine here): the `qsa.cpp` branch calls the same entry points the test
  and the bench run, but its window arithmetic inside the engine's scratch is exercised only by the integrator's gates.
  `BASALT_QSA_ADA_SEL=old` restores the previous path at run time for the comparison.
- The operand swap relies on the tensor core giving the same FP32 result for a k step whichever operand holds a value
  (true on this card in every case tested, hundreds of millions of scores; not a documented guarantee). If it ever
  failed, `qsa_sel_ada_parity` fails (it compares every score).
- New declarations in `qsa_select.hpp` (additive, sm_89 only): the "fused score-and-select entry point" the workstream
  allows, as two calls sharing the group buffer.
- Build parallelism `-j 4` as the brief says (the contract file says `-j 3`).

## 6. Clean-build test suite

Fresh `build-clean` (the contract's configure command), `ctest --test-dir build-clean`:
`99% tests passed, 2 tests failed out of 309` (total 1,655 s; `pdl_order` disabled). The two failures are
`path_utf8_test` and `loader_test`, which fail the same way at the pre-port base (STATUS-integration.md, STATUS-attn.md);
neither touches the QSA code. Passed among others: `qsa_sel_ada_parity` (19 s), `qsa_prompt_attn_parity`,
`qsa_topk_parity`, `qsa_topk_active_parity`, `qsa_scores_parity`, `qsa_union_ada_parity`, `qsa_union_ada_parity_allsplit`.

## 7. Open

- The scorer is now ~93% of the selection at 1M (34 of 37 ms, ~127 TFLOP/s against the 165 TFLOP/s BF16 rate). What
  is left: the score rows' stores (17 GB a chunk at 1M, of which the select reads 1.6%; ~2-4 ms in experiments) and
  the per-stage synchronisation. Skipping the stores of blocks below a per-query lower bound of the K-th score (from a
  sample scored first) would need a validity mask per group; not attempted.
- `group_select_kernel` spends ~0.3-0.7 ms a level a chunk; its histogram atomics collide when scores bunch up. At 32k
  it is half of the new selection (0.84 of 1.68 ms).
- The old path's window sizing in `qsa.cpp` is unchanged (it still targets a 24 MiB window, which this card's
  measurements show is no help to it); the old path is kept only as the fallback and for comparison.
- A chunk whose last query has more than 278,528 complete blocks (past 1,114,112 cells) takes the old path; a fourth
  level (512-block groups) would lift that if contexts past 1M are wanted.
