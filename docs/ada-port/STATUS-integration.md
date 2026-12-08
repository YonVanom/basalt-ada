# Ada port — integration status

Branch `ada-sm89`. One RTX 4090 (24 GB, sm_89, PCIe 4.0 x16), i7-8700K (AVX2), 46 GiB RAM, CUDA 13.3, GCC 13.
Pack: `Qwen4-35B-A3B-NVFP4.basalt` (jesdga/Qwen4-35B-A3B-Basalt, sha256 09bc931b...d07c0), `--kv int8`.

## What was merged

| Workstream | Status file | Result |
| --- | --- | --- |
| foundation | this file | sm_89 accepted (`BASALT_CUDA_CC` 89, `BASALT_ADA`, `BASALT_ADA_DEVICE`), "a"-arch targets mapped to `89-real`, software E2M1 / bf16x2 conversions (`ada_cvt.cuh`, every input tested) |
| WS-FP8 | STATUS-fp8.md | hyper-connection reads (`hc_fp8_mix_read`), `fp8_a8_gemm_f32`, hc8 without clusters; FP8 products exact through f16 MMA (sm_89's e4m3 MMA drops small products) |
| WS-I8 | STATUS-i8.md | sm_89 int8 GEMM (bitwise the Blackwell kernel's results), `mid_chain` / TMA `dense_tc` / `qsa_mid` gated off with trap bodies |
| WS-GDN | STATUS-gdn.md | cluster-free decode recurrence (bitwise), prompt chunk kernel on sm_80 mbarriers, window routing by size |
| WS-FP4 | STATUS-fp4.md | prompt experts on MMQ at every chunk size, window GEMMs and prompt attention on sm_89 |
| integration | this file | exact FP8 in the prompt's `gr_up_mix_q`; no all-resident (tile-expert) windows on sm_89 |

## Integration fixes

- `src/models/qwen4exp/prefill/kernels_body.inc`: `uq_mma` (float) used the plain e4m3 MMA, which on sm_89 drops products
  far below its block's largest (WS-FP8's measurement). It now uses `fp8_tma::mma_fp8_e4m3`'s exact f16 form on Ada.
- `src/models/qwen4exp/decode/verify/lifecycle.cpp`: with every expert resident in VRAM the engine ran the zero-doorbell
  graph with the tile experts (`expert_tile.cuh` / `expert_tma.cuh`), which have no sm_89 body and trap. The 32 GiB pack's
  experts (~17 GB) can all fit on a 24 GB card at short contexts, so this was reachable. An Ada build keeps the doorbell
  graph with the device-planned glue and the dp4a experts, the configuration every workstream tested.

## End-to-end validation (engine on the 4090)

Wikitext-2, 100 chunks of 512, rows 256-510 scored, against a llama.cpp base from unsloth's Q8_0 GGUF
(`llama-perplexity --kl-divergence-base`, base PPL 7.504):

| Model on the 4090 | PPL ratio | KLD mean | KLD median | KLD p99 | Same top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Basalt Ada port, NVFP4 pack (`tools/ppl_gate.py`, T 3) | 1.0082 | 0.0758 | 0.0288 | 0.816 | 88.70% |
| llama.cpp, unsloth UD-IQ4_XS (for scale) | 1.0098 | 0.0670 | 0.0239 | 0.715 | 89.56% |

The two 4-bit quantizations of the same model land close together; a wrong kernel shows KLD many times larger.

Greedy identity (docs/precision/quality.md, "Greedy identity"): 20 chunks at verify-window widths 1, 3 and 7 with
`--adapt-swaps 0`: 5,100 of 5,100 rows bitwise identical between every pair of widths.

Served: Claude Code edit-and-run task, and an MCP tool call with every MCP tool's schema in the prompt (137k tokens), both
correct through `/v1/messages`.

## Speed on the 4090

`basalt-bench -t conv,struct,prose -p 16384,32768 -- --kv int8 --max-context 262144` (DFlash 2 drafting, the default):

| test | 4090 (this port) | RTX 5090 (docs/models/qwen4-35b-a3b.md) |
| --- | ---: | ---: |
| tg conv | 293 tok/s (accept 68.9%) | 445 |
| tg struct | 520 tok/s (accept 94.3%) | 1,080 |
| tg prose | 245 tok/s (accept 61.0%) | 369 |
| pp16384 | 11,162 tok/s | 32,715 |
| pp32768 | 15,342 tok/s | 31,173 |

Served at `--max-context 1048576` (elastic KV, 11.9 GiB ceiling): a 26k-token prompt read at 12,403 tok/s then 274 tok/s
generation; a 607,008-token prompt read in 44 s (13,776 tok/s), needle found, 134 tok/s generation at that depth.

## Known differences from Blackwell

- Prompt chunks of 1,024+ tokens run the experts as W4A8 (MMQ) instead of W4A4 FP4 tensor cores: not lower precision,
  but not bitwise Blackwell's.
- FP8 products are computed exactly per 32-wide block (f16 MMA) and accumulated in FP32, as documented for Blackwell.
- No zero-doorbell graph and no tile experts, even when every expert is resident.
- cuBLAS BF16/F16 prompt products can depend on the chunk width on sm_89 (see STATUS-tests.md).
- Not ported (non-goals): multi-GPU modes, vision/video, other models' FP4/FP8 prompt products (they refuse sm_89).

## Test suite (after the test cleanup, STATUS-tests.md)

`ctest` in the Ada build: 99% passed, 2 failed out of 306 (`pdl_order` disabled on sm_89: it looks for sm_90
instructions). 289 ran and passed, 15 skip with a printed reason (paths that cannot run on sm_89 and that the engine does
not take there). The two failures, `loader_test` and `path_utf8_test`, fail the same way at the pre-port base 03718b9.

The cleanup also made the BF16 / F16 prompt products width-independent on sm_89 (`prefill/gemm.cu`): the published pack's
main products do not use them, and a re-run after it gave bitwise the same wikitext rows (20 chunks) and the same speed
(pp16384 11,007, pp32768 15,434, struct 520, prose 245 tok/s; conv 271 at 64.6% acceptance, a sampled fixture).

Known gap: `native_expert_grouped` still launches trap-bodied stream kernels for 2304 x 1152 NVFP4 / MXFP8 experts on
sm_89; no qwen4exp shape has that width.

## Phase 2: profile-driven optimisation (WORKSTREAMS-perf.md)

Profile (Nsight Systems, 26k / 202k-token prompts and a 380-token decode): see WORKSTREAMS-perf.md. Findings acted on:

- `--ple-io ram` (configuration, not code): with the default SSD reads of the n-gram table a 26k-token prompt stalled
  ~0.6 s on the host; 26k prompts went from ~12k to ~16k tok/s. The table takes 10.7 GB of RAM.
- WS-ATTN (merged): `split_ada_kernel` replaces split-D for int8 KV on sm_89. Static `__shared__` variables had shifted
  split-D's dynamic shared memory off a 128-byte boundary, halving its cp.async fill rate. Bitwise the same outputs
  (its parity tests, and wikitext rows identical to the pre-merge engine); 1.75-1.9x faster per call up to 128k.
  End to end, alternating old / new on the same 202k-token prompt beside a desktop load: 14.9 / 15.6 s old,
  14.1 / 14.3 s new (6-8%). At 512k-1M the selection kernels (`block_scores_bf16`, `topk_part`) now lead; fixing them
  needs `prefill/qsa.cpp` windows sized for the 4090's L2 (STATUS-attn.md).
- WS-HCF (not merged, branch `worktree-agent-a9cd48bfb33fa576e`): a fused one-kernel hyper-connection read, bitwise the
  same but not faster - in a CUDA graph the four kernels are ~0.06 us apart and the time is each stage's latency
  (STATUS-hcf.md).

Fixed along the way: `gdn_window_steps_test` raced its own copies against a non-blocking stream (a test bug: it failed
only beside other GPU work); the Ada CMake fragments are included only with BUILD_TESTING.
Correction (phase 3): the "nondeterministic engine" after the WS-ATTN merge was not a stale build. That run started with
less free VRAM (the desktop was using the GPU), so its expert cache held 9,672 of 10,240 slots and some experts were
computed on another path, which rounds differently - documented Basalt behaviour ("pin the placement first"). Bitwise
comparisons need the full expert cache (an idle GPU) or pinned placement (`--adapt-swaps 0 --expert-cache N`).

Validation after phase 2 (clean build): ctest 99% passed, 2 failed out of 308 (`loader_test`, `path_utf8_test`,
pre-existing); 20-chunk wikitext rows bitwise identical to the pre-phase-2 engine, and to each other over two runs.

## Phase 3: WS-SEL, WS-HCS, WS-HCB, WS-MOE (WORKSTREAMS-perf2.md)

Merged, each bitwise the same as the path it replaces (its own old-vs-new tests), each with a runtime switch back:

| Workstream | Change | Switch to the old path | Measured by the workstream |
| --- | --- | --- | --- |
| WS-SEL | exact block selection through group maxima (prompt) | `BASALT_QSA_ADA_SEL=old` | selection per chunk 1.43x (32k) to 2.13x (1M) faster |
| WS-HCS | three-kernel decode hc read (finish stage removed) | `BASALT_HC_READ=old` | 9.07 -> 7.04 us hot, 9.92 -> 9.26 us cold at T=1 |
| WS-HCB | one hc read per verify window instead of one per token | `BASALT_HC_WINDOW=token` | 80 reads of a 4-token window 2.42 -> 0.80 ms (cold) |
| WS-MOE | prompt experts: activations quantized once per token, SwiGLU straight to q8_1, MMQ gate/up with cp.async | `BASALT_ADA_MMQ=0` | expert layer 10-14% faster at 1k-16k tokens a chunk |

End-to-end gates on a clean build (idle GPU, full expert cache):
- ctest: 99% passed, 2 failed out of 312 (`loader_test`, `path_utf8_test`, pre-existing).
- Wikitext 20 chunks: rows bitwise identical to the pre-phase-2 engine with every new path on, with every one off, and
  with each one alone; also beside a concurrent GPU load. Verify widths 1 / 3 / 7: bitwise identical.
- 202k-token prompt, 300 greedy tokens, placement pinned (`--adapt-swaps 0 --expert-cache 8192`): output identical
  with every new path on and every one off. Prompt 12,368 -> 14,963 tok/s (+21%), generation 266.6 -> 355.4 tok/s (+33%).
  Unpinned (full adaptive placement): 14,189 -> 17,217 tok/s and 280 -> 379 tok/s.
