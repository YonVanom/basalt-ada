<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="480"></picture></p>

## This fork: Basalt on NVIDIA Ada (RTX 4090)

This fork runs Basalt on the NVIDIA RTX 4090 (Ada, sm_89). Upstream Basalt runs only on Blackwell GPUs.
The port supports one model, **Qwen4-35B-A3B**, on one GPU. All changes are on the branch
[`ada-sm89`](https://github.com/YonVanom/basalt/tree/ada-sm89). The Blackwell code is not changed: each Ada change is
behind `BASALT_ADA` (host code) or `BASALT_ADA_DEVICE` (GPU code).

The RTX 4090 does not have thread-block clusters, the Tensor Memory Accelerator (TMA) or block-scaled FP4/FP8 matrix
instructions. For each of these, the port uses an equivalent method that the 4090 has. Each replacement has a test
against Basalt's reference implementation. Details: [`docs/ada-port/`](docs/ada-port/).

### Build and run

You need CUDA 13, GCC 13 or newer, CMake 3.24 or newer and Python 3.12 (for the server).

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build
pip install -r requirements.txt
bin/basalt serve Qwen4-35B-A3B-NVFP4.basalt --kv int8 --max-context 1048576 --ple-io ram
```

Use `--ple-io ram`. It keeps the n-gram table (about 11 GB) in RAM. With the default, the engine reads the table from
the SSD at the start of each prompt.

### Speed

**Test system:** NVIDIA RTX 4090 (24 GB, PCIe 4.0 x16, driver 580.196.07, power limit 500 W) · Intel Core i7-8700K
(6 cores / 12 threads, AVX2, no AVX-512) · 48 GB DDR4-2667 (3 × 16 GB, so 32 GB dual-channel and 16 GB single-channel) ·
model files on a Samsung 9100 PRO NVMe SSD · Ubuntu 22.04, kernel 6.8, CUDA 13.3.

Model: Qwen4-35B-A3B (`Qwen4-35B-A3B-NVFP4.basalt`), `--kv int8`.

| Test | Original port | Original port + `--ple-io ram` | Optimized |
| --- | ---: | ---: | ---: |
| Prompt reading, 26k tokens (tokens/s) | 8,399 | 13,916 | 15,965 |
| Prompt reading, 16k tokens (tokens/s) | 9,827 | 13,049 | 13,341 |
| Prompt reading, 32k tokens (tokens/s) | 13,679 | 13,524 | 14,732 |
| Read a 607k-token prompt and answer (seconds) | 51.2 | 51.9 | 39.0 |
| Generation, conversation (tokens/s) | 264 | 269 | 334 |
| Generation, structured output (tokens/s) | 470 | 492 | 758 |
| Generation, prose (tokens/s) | 208 | 219 | 264 |

"Original port" is the first version that runs on the 4090, with the default n-gram setting. The 26k and 607k tests use
`--max-context 1048576`. The other rows are `basalt-bench` at `--max-context 262144`. Each value is one run: differences
of less than approximately 10% are in the range of normal variation.

### Optimizations

Optimizations 1 to 5 give the same output, bit for bit, as the code that they replace. A test compares the two.
An environment variable switches each optimization off, for comparison.

1. **Prompt attention.** In prompt reading, each token looks at the earlier tokens (attention). One attention kernel
   loaded its data at half the possible speed: small variables in its shared memory moved a large buffer off its 128-byte
   boundary. A new kernel removes these variables and unpacks the 8-bit keys and values in registers.
   Off: `BASALT_QSA_ADA_ATTN=old`.
2. **Token selection.** The model looks only at the most important blocks of earlier tokens. The engine gave a score to
   each block and sorted all scores. Now it also keeps the highest score of each group of blocks. It selects the best
   groups first, then the best blocks in these groups. The result is the same, with much less work. The gain increases
   with the context length. Off: `BASALT_QSA_ADA_SEL=old`.
3. **Expert path in prompt reading.** Each token goes to 8 of 256 experts. The engine converted the input of each token
   to 8-bit values 8 times, one time for each expert. Now it converts each token one time. The activation (SwiGLU) writes
   its result directly in the 8-bit format that the next step needs. Off: `BASALT_ADA_MMQ=0`.
4. **Shorter hyper-connection mix.** The model keeps four parallel copies of its hidden state. Each layer mixes them.
   During generation, one mix used four short kernels in a sequence, and the delay of each step controlled the time.
   The mix now uses three kernels. Off: `BASALT_HC_READ=old`.
5. **One mix for each verify window.** With speculative decoding, the main model checks several drafted tokens together.
   The engine did the hyper-connection mix one time for each of these tokens. Now it does one mix for all of them.
   One mix of 8 tokens takes almost the same time as one mix of 1 token. The gain is largest when the drafts are long,
   for example in structured output. Off: `BASALT_HC_WINDOW=token`.
6. **Experts on full-rate tensor cores.** A GeForce card runs 16-bit floating-point matrix operations on its tensor
   cores (the matrix units of the GPU) at half rate. [gpu-unlock](https://github.com/Zagitta/gpu-unlock) is a separate
   kernel module that removes this limit. Basalt measures the rate at start. At the full rate, the experts of long
   prompt chunks use a kernel that multiplies the 4-bit weights exactly with 16-bit inputs. Prompts of 32,000 tokens
   or more are then about 17% faster to read. This optimization does not give the same bits as the code that it
   replaces: it does not round the inputs to 8 bits. A test on Wikipedia text shows the same output quality.
   Without gpu-unlock, Basalt does not use this kernel. Off: `BASALT_ADA_FP4A=0`.

---


Basalt is a local inference engine for large language models: **Qwen3.8-Flash-Next**, **DeepSeek-V4.1-Flash**, **Qwen3.8-27B**, **Qwen4-35B-A3B**, **Qwen3.6-35B-A3B**, **Hy4-flash**, **Inkling 2 Mini**, **ERNIE-5.5-Flash**, **Gemma 4** and **GLM-5.3-Flash**. It runs
on an NVIDIA Blackwell GPU (sm_120) on Linux and Windows x64, and on the DGX Spark (GB10, Arm64), with what does not fit in VRAM
(the experts of a mixture-of-experts model) in system RAM, and optionally on more GPUs. The server speaks the OpenAI and Anthropic APIs. Website: [basalt.jgulfo.com](https://basalt.jgulfo.com).

<p align="center"><img src="docs/img/frontend.gif" alt="The Basalt web UI while a reply streams" width="720"></p>

**Help wanted:** spare Blackwell compute for testing? See [Contributing](CONTRIBUTING.md#other-ways-to-help).

Questions, help or just hanging out: join the [Discord](https://discord.gg/HMakYWw9G6).

<p align="center">
  <a href="https://github.com/sponsors/jesdga95"><img src="assets/donate/github.svg" height="44" alt="Sponsor on GitHub"></a>
  <a href="https://ko-fi.com/jesdga"><img src="assets/donate/kofi.svg" height="44" alt="Support on Ko-fi"></a>
  <a href="https://paypal.me/jesdga"><img src="assets/donate/paypal.svg" height="44" alt="Donate on PayPal"></a>
</p>

## Requirements

- Linux x86-64 with AVX2, or Windows 10 1903+ x64, with an NVIDIA Blackwell GPU (compute capability 12.0) ([platforms](docs/platforms.md)).
- Or a DGX Spark or another GB10 machine: Linux Arm64 with its integrated Blackwell GPU (12.1) ([Arm64](docs/arm64.md)).
- Or an RTX Spark laptop: Windows on Arm with the N1X's integrated Blackwell GPU (12.1), built from source ([Arm64](docs/arm64.md#windows-on-arm)).
- CUDA 13.
- CMake 3.24+ and Ninja, GCC 13+ (Linux), Python 3.12+, and enough system RAM for the experts that do not fit in VRAM.
- The prebuilt Linux archives need glibc 2.38 and a libstdc++ with `GLIBCXX_3.4.32` (GCC 13's), so they do not run on Ubuntu 22.04 (glibc 2.35). Build from source or use the container image there ([platforms](docs/platforms.md#release-archives)).

## Quick start

Prebuilt Linux (x64 and Arm64) and Windows archives are attached to each [release](https://github.com/jesdga95/basalt/releases) ([what they need](docs/platforms.md#release-archives)); otherwise build from source:

```sh
git clone https://github.com/jesdga95/basalt && cd basalt
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=all
cmake --build build                     # bin/basalt, bin/basalt-bench, bin/basalt-probe, bin/basalt-vision
                                        # Windows: from an x64 VS 2022 prompt ([platforms](docs/platforms.md#building-on-windows))
                                        # Ninja runs one compile a CPU thread; another generator: [building](docs/building.md#the-generator)
                                        # -DBASALT_MODELS is required: all, or the ids of the models you want, such as -DBASALT_MODELS=qwen4exp ([building](docs/building.md#building-only-some-models))
pip install -r requirements.txt
hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-NVFP4-DQ6_K.basalt --local-dir models
```

Put the settings in `basalt_config.json`:

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen3.8-FN-NVFP4-DQ6_K.basalt", "gpu": "0,1", "gpu-mode": "peer", "kv": "int8" }],
  "engine": { "resident-experts": true },
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

The server listens on 127.0.0.1. Every setting: [configuration](docs/configuration/index.md). More examples:
[example configurations](docs/configuration/examples.md).

## Models

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) | [precision](docs/precision/deepseek41.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs)) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |

Every model reads documents (PDF, text), and its drafter is on by default unless the table says otherwise.

All models compared, with each one's context limit, flags and cards: [models](docs/models/index.md).

## Video

Qwen4-35B-A3B, Qwen3.8-Flash-Next and Qwen3.8-27B read video; DeepSeek, Hy4-flash, Inkling 2 Mini, ERNIE-5.5-Flash, Gemma 4 and GLM-5.3-Flash do not. A video is named like an image in a chat message, and needs
`--vision` and FFmpeg on the machine. Flash-Next decodes frames on the GPU with NVDEC; the 27B decodes them on the CPU.
How a request names a video, and the limits: [video](docs/running.md#video).

## Documentation

- **Run:** [running](docs/running.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [documents](docs/configuration/documents.md),
  [diagnostics](docs/configuration/diagnostics.md), [basalt-probe](docs/probe.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md), [DeepSeek](docs/models/deepseek41.md),
  [Qwen3.8-27B](docs/models/qwen38-27b.md), [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md), [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md), [Hy4-flash](docs/models/hy4-flash.md), [Inkling 2 Mini](docs/models/inkling2.md),
  [ERNIE-5.5-Flash](docs/models/ernie55.md), [Gemma 4](docs/models/gemma4.md),
  [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality-suite.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).

## Credits

- **Code:** [Strata](https://github.com/Niko1221/Strata), the project Basalt forks (MIT); [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert
  kernels are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash) and [Google](https://huggingface.co/google) (Gemma 4), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.

Thank you to everyone who has [contributed](https://github.com/jesdga95/basalt/graphs/contributors) or
[sponsored](https://github.com/sponsors/jesdga95) the project.

## License

MIT, see [LICENSE](LICENSE).
