# Ada (sm_89, RTX 40) port of the Qwen4-35B-A3B engine — engineering contract

Branch `ada-sm89`. Build: `-DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=89`. Target card: one RTX 4090 (24 GB,
sm_89), PCIe 4.0 x16, Intel i7-8700K (AVX2, 6 cores), 46 GiB RAM. The pack is `Qwen4-35B-A3B-NVFP4.basalt` (32 GiB), so
part of the routed experts live in the RAM tier.

This file is binding for every workstream. The per-workstream scope, interfaces and acceptance tests are in
`WORKSTREAMS.md`.

## 1. Goals and non-goals

- Goal: `bin/basalt serve` runs Qwen4-35B-A3B on one RTX 4090, single card, with `--kv int8`, prompts of any length up to
  `--max-context`, decode with MTP and DFlash 2 drafting, numerically equivalent to the Blackwell engine (section 4).
- Goal: performance tuned for the 4090 where it is cheap to do so; correctness first.
- Non-goals: other models, multi-GPU modes (`peer`, `split`, `tensor`, `pool`), vision and video, Windows, Arm64. Paths
  for those may stay unbuilt or refuse an sm_89 card with a clear message.

## 2. The Blackwell code is not changed

- Every change to an existing file is additive: an Ada body behind `#if BASALT_ADA` (host code) or
  `#if BASALT_ADA_DEVICE` (device code), both from `include/basalt/core/cuda_cc.hpp`, or a new file that only an Ada
  build compiles. The `#else` / Blackwell branch keeps its text. A Blackwell build (`BASALT_CUDA_CC` 120/121) must
  preprocess to the same code as before the port.
- CMake changes are guarded by `if(BASALT_CUDA_CC STREQUAL "89")`.
- Do not "clean up", reformat or refactor code outside your Ada branches.

## 3. Interfaces are fixed

- Host-callable functions (declared in `include/basalt/**/*.hpp` and `src/**/*.hpp`) keep their exact signatures and
  their documented contract: preconditions, which buffers are read and written, output layout, element type and scaling,
  the stream they run on (all GPU work on the given stream; no host synchronisation that the Blackwell path does not do),
  and whether they may be captured in a CUDA graph.
- Workspace / shared-memory sizing functions must report what the Ada body needs (under `BASALT_ADA`).
- Memory layouts that another component reads are frozen: KV cache cells (int8 / fp16 / others), recurrent (GDN) state,
  hyper-connection streams, expert slot and RAM-tier layouts, staging buffers, the `.basalt` pack. If an Ada kernel
  wants a different layout it converts internally.
- If you need a change to an interface or to a file outside your scope, do not make it: describe it in your status file
  (section 8) with the reason. A small additive hook is acceptable only if the workstream contract allows it.

## 4. Numerics

- An Ada body must compute the same function as the Blackwell body. Its results must match the existing validated
  reference (scalar dequantizers / CPU reference / ggml-validated reference used by the existing parity test) within that
  test's tolerance. Checking a kernel against another copy of itself proves nothing.
- Never lower precision against the Blackwell path. Accumulate in FP32 where the Blackwell path does.
- Substitutions that are exact, and should be preferred:

| Blackwell feature | Ada replacement |
| --- | --- |
| `mma ... kind::mxf4nvf4.block_scale` (NVFP4: E2M1 values, UE4M3 scale per 16) | dequantize E2M1 x UE4M3 to FP16 (exact: at most 6 significant bits, range <= 2688), `mma.sync m16n8k16 f16` with FP32 accumulate, the per-tensor FP32 scale in the epilogue; or the integer per-16-scale dot of `src/prefill/mmq/instances/mmq_nvfp4.cu` |
| `mma ... kind::mxf8f6f4.block_scale` (E4M3 with UE8M0 per 32) | `mma.sync m16n8k32 e4m3.e4m3 f32` per 32-wide k block, the power-of-two block scales applied to that block's FP32 partial |
| TMA (`cp.async.bulk.tensor`), `cp.async.bulk` | `cp.async.cg` 16-byte tile loaders with `cp.async.commit_group` / `wait_group` and `__syncthreads`, multi-stage where it pays |
| `mbarrier` with transaction counts | `cp.async` groups, `__syncthreads`, or named barriers (`bar.sync id, n`) |
| thread-block clusters / distributed shared memory | one larger CTA, a two-kernel split, or a deterministic global-memory reduction |
| `cp.async.bulk.prefetch` | `prefetch.global.L2` or nothing |
| `griddepcontrol`, `setmaxnreg` | nothing (`pdl.hpp` already compiles them out below sm_90; PDL launch is runtime-gated) |

- Shared memory: at most 99 KiB per block with opt-in (`cudaFuncAttributeMaxDynamicSharedMemorySize`), 100 KiB per SM.
- FP8 (E4M3) tensor-core MMA exists on sm_89 and may be used where the Blackwell path already rounds to E4M3.

## 5. Determinism

- Basalt guarantees that greedy output is bitwise identical with drafting on and off, and between two runs with the tiers
  pinned. That requires a row's result not to depend on the verify-window size, the batch composition or timing.
  Ada bodies must keep every such property the Blackwell body has (read the comments in the file you port).
- No floating-point atomics in reductions whose order would vary between runs, unless the Blackwell path already does it.

## 6. Tests

- Every Ada body has a parity test that runs on the 4090: the existing test built for sm_89, or a new one under
  `tests/kernels/ada/`, registered with `basalt_gpu_test` and label `ada`, against the validated reference.
- Tests cover the shapes qwen4exp uses (the `kA3b` shape: see `src/models/qwen4exp/meta.hpp`), including the edge
  sizes the engine uses (window T = 1..8 and the batch windows, prompt chunks, odd tails).
- Integration (done by the integrator, not by workstreams): `tools/ppl_gate.py` wikitext KLD against a Q8_0 llama.cpp
  base, greedy identity with drafting on/off, and a served Claude Code task.

## 7. Working rules for agents

- Work only in your own git worktree and your own build directory. Configure with:

```sh
E=/home/yon/basalt/.conda-env; export PATH=$E/bin:/usr/local/cuda/bin:$PATH
CC=$E/bin/x86_64-conda-linux-gnu-gcc CXX=$E/bin/x86_64-conda-linux-gnu-g++ cmake -S . -B build-ws -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=$E/bin/x86_64-conda-linux-gnu-g++
cmake --build build-ws -j 3 --target <your targets>
```

- Also pass `-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache`
  and export `CCACHE_BASEDIR=/home/yon CCACHE_NOHASHDIR=true`: a shared cache already holds every unchanged object of
  this branch, so a fresh worktree builds in minutes. Run a test with `ctest --test-dir build-ws -R <name> --output-on-failure`.

- `-j 3` at most: up to five builds share 12 CPU threads.
- The GPU is shared: run only short tests (under a minute each). Do not run the full engine, servers or long benchmarks.
  Do not start or stop systemd services, and do not touch other directories (`~/strata`, `~/llama.cpp*`, `~/.config`).
- Do not push. Commit on your worktree's branch, small commits, messages starting `Ada port (<workstream>):`, ending with
  the line `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## 8. Deliverable

- Commits, plus `docs/ada-port/STATUS-<workstream>.md`: what changed (file by file), the tests run with their exact
  commands and results, every deviation from this contract and why, known gaps, and performance notes (microbenchmarks
  if a bench exists).
- If something cannot be done within the contract, stop that item, say so in the status file, and continue with the rest.
