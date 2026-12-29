![ThunderLLM](media/thunderllm.svg)

**English** · [Русский](README.ru.md) · [What's new](#whats-new) · [Profiles](#cuda-profiles) · [CLI flags](#cli-and-server) · [Build and run](#build-and-run) · [API](tools/server/README.md) · [GPL-3.0](LICENSE)

Run GGUF models locally on a V100 or a mix of NVIDIA GPUs. ThunderLLM builds on [llama.cpp b12723](#standard-llamacpp-flags-and-settings) and includes a CLI, an OpenAI-compatible HTTP server and a quantizer.

## How ThunderLLM speeds up inference

The available optimizations depend on the model, GPU and [launch profile](#cuda-profiles).

- **Matrix multiplication.** ThunderLLM rearranges quantized weights in GPU memory and selects CUDA kernels to match the matrix dimensions.
- **GPU execution.** Fused operations reduce memory traffic. Replaying CUDA graphs cuts the overhead of launching the same steps for each token.
- **Model placement.** Profiles can split layers across GPUs or dedicate a separate GPU to image processing.
- **Mixture of experts (MoE).** When GPU memory is tight, ThunderLLM can keep frequently used experts on the GPU and load others while processing the prompt.
- **Long prompts.** Sparse attention (QSA) selects blocks of context and reuses indices for blocks that have not changed.
- **Text generation.** Speculative decoding with MTP or DFlash lets the main model verify and accept several proposed tokens in a single pass.
- **Token selection.** The GPU can send the CPU a short list of top candidates. If scores tie at the cutoff, the server checks the full vocabulary.
- **Chat and concurrent requests.** The server can reuse a shared prefix from the KV cache across slots. `--prefill-pace` limits how much time new prompts take while another answer is streaming.

[What the fork adds](docs/features.md) · [Tool flags](#model-preparation-benchmarks-and-integrations) · [Mistral 5 Nano Q3 performance chart](docs/mistral-nano.md#measured-q3-context-use)

## Command line

![ThunderLLM startup screen with Qwen3-0.6B and chat commands](media/cli/launch.png)

[Chat with a model](docs/cli-examples.md#chat-with-a-model) · [Read a file](docs/cli-examples.md#read-a-file) · [Narrow terminals](docs/cli-examples.md#narrow-terminals)

## ThunderLLM flags

### CUDA profiles

Use [`profiles/launch.py`](profiles/README.md) to run any of the eight profiles. Without `--execute` the launcher prints the server command and environment settings. To check a specific profile, run one of these commands.

```sh
python3 profiles/launch.py swift-512k --help
python3 profiles/launch.py mistral-nano-256k-q3 --help
```

| Profile | Flags and usage |
| --- | --- |
| All | `--server FILE` · `--model GGUF` · `--devices IDS`<br>Required. Supply the server executable, the model or its first shard and a comma-separated list of GPU indices or UUIDs. |
| All | `--port N` · `--library-dir DIR` · `--execute`<br>Override the port, add library directories and launch after GPU checks. Repeat `--library-dir` for multiple directories. |
| Qwen4, Swift 4 and Nano | [`--abliterated` or `--abliterated-lora GGUF`](docs/abliterated-lora.md)<br>Load one local adapter alongside the base model. |
| [`swift-512k`](docs/swift-volta.md#run) | `--mmproj GGUF` · `--ru-template FILE`<br>The projector is required. Russian guidance is optional. |
| Swift Standard | `--draft-ids FILE` · `--mtp-gguf GGUF` · `--optimize-mtp`<br>External MTP and optimized decoding can be enabled independently. Both require matching draft token IDs. |
| Swift Fast | `--fast` · `--lora GGUF`<br>Enable Q8_0 projections and optionally load one adapter at scale 1.0. |
| [`mistral-nano-256k-q3`](profiles/mistral-nano-256k-q3.json) and [`mistral-nano-256k-q4`](profiles/mistral-nano-256k-q4.json) | `--draft-model GGUF` or `--draft GGUF`<br>Enable MTP on the V100. Omit the draft for target-only decoding. |
| Nano Q3 and Q4 | `--draft-length N` or `--spec-draft-n-max N`<br>Maximum draft tokens per step. Defaults to 2 for Q3 and 3 for Q4. |
| Nano Q3 and Q4 | `--tensor-split A,B` · `--cpu-experts BLOCKS`<br>Set relative RTX 3060 and V100 weights and select blocks with experts on CPU. Defaults are `13,28` and `none` for Q3, `10,31` and `18,19,20,23,25` for Q4. |
| `qwen4-256k` and `qwen4-512k-vision` | `--mmproj GGUF`<br>The text profile only needs the shared arguments. Vision requires the projector. |
| `qwen4-256k-dflash2` | `--draft GGUF` · `--draft-length N`<br>Supply a DFlash2 draft. Choose 2 or 3 proposals per step (default 3). |
| `qwen131k` | `--mmproj GGUF` · `--draft GGUF` · `--log FILE`<br>Supply the projector, draft and log file. |
| `glm98k` | `--ngram FILE` · `--template FILE`<br>Supply the n-gram cache and chat template. |

[62 environment variables by profile](profiles/environment.md) · [Nano settings](docs/mistral-nano.md#runtime-details) · [Swift kernels](docs/swift-volta.md#switching-kernel-sets) · [DFlash2](research/validation/volta-dflash2.md#runtime-switches)

### CLI and server

The following flags work with both `llama-cli` and `llama-server`, except for the server-only `--prefill-pace`.

| Flag | Effect | Default |
| --- | --- | --- |
| [`--abliterated`](docs/abliterated-lora.md) or `--abliterated-lora GGUF` | Select the adapter beside the first model shard or supply its path. Applies to the Qwen4 or Nano target at scale 1. | Off |
| `--prefill-pace P` | Limit the share of time spent processing new prompts while other requests generate tokens. Within 1–99, lower values favor ongoing responses. | 30%. `0` disables pacing, `100` removes the limit. |
| `--fit-mmproj on\|off` or `-fit-mmproj` | Include projector memory in `--fit`. When off, reserve it with `--fit-target`. | `on` |
| `--spec-draft-window N` | Let the MTP draft attend to the last N positions. Use `0` for the full context. | `32768` |
| `--spec-draft-ubatch N` | Set the draft microbatch size. This is a new alias for `--spec-draft-n-ubatch`. | `0` inherits the target's `-ub`. |
| `--dump-expert-routing FILE` | Save per-expert routing counts and launch counts when the model unloads. | Off |
| `--expert-profile FILE` | Use those counts to prioritize frequently used experts in GPU memory. | Uniform placement |
| `--dump-routing-trace FILE` | Record the top-k experts selected for each token in a binary trace. | Off |
| `--dump-routing-trace-size N` | Set the trace buffer size per GPU in MiB. N must be positive. | `4` |

With multiple GPUs, both dump options write one `FILE.devN` per GPU. Concatenate the **text** routing counts for `--expert-profile`. The binary trace is for analysis.

### Extended llama.cpp flags and GGUF conversion

| Option | ThunderLLM behavior |
| --- | --- |
| `--mmproj-device CUDA0,CUDA1` | Accepts a list of projector devices. Use `none` for CPU. |
| `--spec-type draft-eagle4` | Enables EAGLE4 with a compatible draft supplied via `--spec-draft-model`. |
| `--override-tensor` | Also accepts extra buffer types registered by a backend. |
| `--fit-target` | Reserves 1,024 MiB per device by default, or 800 MiB for expert-parallel tensor splits. |
| `--port` | The standalone server listens on port `8080` by default. Upstream b12723 uses `9931`. |
| [`convert_hf_to_gguf.py`](convert_hf_to_gguf.py) `--mtp --mtp-shared-embd` | Supported drafts reuse the target's token embeddings, output norm and output head. Set `<arch>.nextn_shared_target_tensors` to true separately. NemoChonk requires a complete draft with `--mtp` alone. |

For direct launches, `LLAMA_ARG_PREFILL_PACE`, `LLAMA_ARG_FIT_MMPROJ` and `LLAMA_ARG_SPEC_DRAFT_WINDOW` set the corresponding options. For the draft microbatch, use `LLAMA_ARG_SPEC_DRAFT_UBATCH` in place of `LLAMA_ARG_SPEC_DRAFT_N_UBATCH`.

### Model preparation, benchmarks and integrations

| Tool | Flags and settings |
| --- | --- |
| [Swift preparation](profiles/swift_prepare.py) | `--model GGUF` reads the model. `--draft-ids FILE` writes token IDs and `--ru-template FILE` optionally writes a template. Pass the resulting files to `swift-512k`. |
| [Qwen4 benchmark](profiles/qwen4-bench.py) | `--server localhost:8080` sets the endpoint. Choose `--task count` or `--task prose`. `--depths 8192 131072 262144`, `--reps 3` and `--predict 160` set prompt lengths, repetitions and output length. |
| [Qwen4 snapshots](profiles/README.md#verification-on-sm70) | `--snapshot none` evaluates the entire prompt. Both `create` and `reuse` require a server with `--slot-save-path`. `--tail 4096` sets the suffix length. `--no-mtp` checks that the server proposed zero draft tokens. |
| [V100 expert calibration](scripts/v100-expert-profile.sh) | `--model`, `--file` and `--output` specify the model, corpus and text file for `--expert-profile`. Optional flags include `--ctx`, `--chunks` and `--bin-dir`. Arguments after `--` go to `llama-perplexity`. |
| [Routing statistics](tools/moe-route-stats/moe-route-stats.cpp) | `llama-moe-route-stats -m model.gguf -f prompt.txt -n 64 -o stats.bin` records prefill and decode counts separately in the binary MRS1 format. |
| [Qwen3.8 and DFlash2 downloads](scripts/v100-get-models.sh) | Select `-s hf` or `-s modelscope`, set the model directory with `-d DIR` and point `-q FILE` at `llama-quantize`. |
| [Oboro VRAM two-GPU tests](tools/oboro-vram/README.md#examples-and-benchmarks) | In `split_linear.py` and `split_search.py`, pass `--run` to start. Set the transfer route with `--route`, split rows with `--first-rows` and control warmup and repetitions with `--warmup` and `--repeats`. |
| [LibreChat](integrations/librechat/README.md) | `apply.py CHECKOUT` checks the patch. Add `--apply` to write it. In `tests/verify_reuse.py`, pass `--server` and `--model` and optionally add `--openai-sdk` to test SDK streaming. |

### Standard llama.cpp flags and settings

ThunderLLM retains the standard options from [llama.cpp **b12723**](https://github.com/ggml-org/llama.cpp/tree/b12723) (`1.0.0-dev`, [`abca6920`](https://github.com/ggml-org/llama.cpp/commit/abca6920035ed77c1d80eaf23d066e9d3a7c5b23), November 25, 2026).

[CLI flags](https://github.com/ggml-org/llama.cpp/blob/b12723/tools/cli/README.md#usage) · [Server flags](https://github.com/ggml-org/llama.cpp/blob/b12723/tools/server/README.md#usage) · [INI presets](https://github.com/ggml-org/llama.cpp/blob/b12723/docs/preset.md) · [Build options](https://github.com/ggml-org/llama.cpp/blob/b12723/docs/build.md)

See the full ThunderLLM tables for [llama-cli](tools/cli/README.md#usage), [llama-server](tools/server/README.md#usage) and [llama-completion](tools/completion/README.md#usage). Run each binary with `--help` to check your build.

## Build and run

For a V100 and RTX 3060, use CUDA 12.9 and CMake. Supply your own GGUF file.

```sh
git clone https://github.com/biscet/ThunderLLM.git
cd ThunderLLM
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="70-real;86-real"
cmake --build build --parallel --target llama-server llama-cli llama-quantize
build/bin/llama-server -m /path/to/model.gguf --host 127.0.0.1 --port 8080
```

Check `curl http://127.0.0.1:8080/health`. Set your client's base URL to `http://127.0.0.1:8080/v1`.

To chat with the running server, open another terminal and run `build/bin/llama-cli --server-base http://127.0.0.1:8080`. To load a GGUF directly, run `build/bin/llama-cli -m model.gguf`. Use `--color off` for a plain text header without colors.

For CPU, replace both CUDA options with `-DGGML_CUDA=OFF -DGGML_METAL=OFF`.

[LibreChat setup](integrations/librechat/README.md) · [Build checks](research/validation/README.md) · [Runtime internals](docs/thunderllm-runtime.md) · [Benchmarks](research/README.md) · [Third-party licenses](licenses/README.md) · [llama.cpp-v100](docs/v100/README.en.md)

## What's new

| [ThunderLLM v3.1.0](https://github.com/biscet/ThunderLLM/releases/tag/v3.1.0) | Changes |
| --- | --- |
| [Abliterated LoRA](docs/abliterated-lora.md) | Load a local adapter for Qwen4 35B A3B, Swift 4 or Mistral 5 Nano. Use `--abliterated` beside the model or `--abliterated-lora GGUF` for another location. |
| [Launch profiles](profiles/README.md) | Six profiles support both options. The adapter stays off by default. |
| [Release history](WHATS_NEW.md) | Conversion, validation and CPU fixes, plus earlier releases. |
