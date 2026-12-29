![ThunderLLM](media/storm.png)

# What's new in ThunderLLM

**English** · [Русский](WHATS_NEW.ru.md) · [Back to README](README.md)

## What's new in v3.1.0

| Area | Change |
| --- | --- |
| [Local adapters](docs/abliterated-lora.md) | `llama-server` and the local `llama-cli` can select an FP16 GGUF LoRA by model architecture. The adapter runs at scale 1. The base GGUF stays unchanged. |
| [Profiles](profiles/README.md) | Three Qwen4 profiles, Swift 4 and both Mistral Nano profiles accept `--abliterated` or `--abliterated-lora GGUF`. |
| [Conversion](scripts/prepare-abliterated-lora.py) | Convert the pinned Qwen4 GGUF and Nano PEFT adapters to FP16 GGUF. The converter checks input hashes, tensor pairs and the output values. |
| Validation | Startup rejects missing, duplicate and incompatible adapters. For a remote CLI session, enable the LoRA on the server. |
| CPU and MoE | Qwen4 keeps its original gate and up projections on CPU. The V100 MoE path now feeds the original input to the LoRA branch when the base weights use a folded Hadamard transform. |

## What's new in v3.0.2

The [README](README.md#how-thunderllm-speeds-up-inference) now explains how the runtime uses quantized matrix multiplication, CUDA graph replay and expert placement. It also covers sparse attention, KV cache reuse across slots, draft verification, GPU candidate selection and scheduling new prompts during generation.

This release updates documentation and version metadata. Inference code and launch settings are unchanged from v3.0.1.

## What's new in v3.0.1

The `llama-cli` startup screen shows the model, build and available commands. The header shrinks on narrow terminals and switches to plain text when color is off. See the [terminal examples](docs/cli-examples.md) for a chat session, `/read` and layouts at 80 and 48 columns.

The [flag reference](README.md#thunderllm-flags) covers the eight CUDA profiles, CLI, server and utility commands. Compare [62 environment variables](profiles/environment.md) by profile. To inspect the command and settings before starting the server, omit `--execute`.

[Feature tables](docs/features.md) and the [Mistral Nano chart](docs/mistral-nano.md#measured-q3-context-use) now live in dedicated guides. The chart uses the v3.0.0 measurements.

## What's new in v3.0.0

Run [Mistral 5 Nano 95B A7B Preview](docs/mistral-nano.md) on an RTX 3060 (12 GiB) and a V100 (32 GiB). The Q3 profile decoded **104.24 tokens/s** across six short responses. A fresh 261,888-token prompt took **238.4 s** to process.

| Feature | How to use it |
| --- | --- |
| [Two 256K text profiles](profiles/README.md#mistral-5-nano-95b-a7b-preview-at-256k) | Q3 keeps all routed experts on the GPUs. Q4 places the expert matrices of five blocks on the CPU. The 262,144-token slot includes the answer. Only Q3 was tested near capacity. |
| [External MTP](docs/mistral-nano.md#runtime-details) | Pass a matching MXFP4 draft with `--draft-model`. Q3 proposes up to two tokens per step and Q4 up to three. The target verifies every proposal. Omit the option for target-only decoding. |
| [CUDA and measurements](docs/mistral-nano.md#measured-q3-context-use) | Q3 combines recurrent updates and grouped projections and fetches selected KV rows. At 261,888 tokens it read **1,098.7 tokens/s** and generated **98.6 tokens/s**. Both builds retrieved the code, but the reasoning differed. |
| [Upgrading from v2](docs/mistral-nano.md#upgrading-from-v2) | Rebuild the server, shared libraries and linked applications together for ABI 3. Supply the GGUFs separately. Existing Swift launch commands still work. |

<details>
<summary>CLI startup screen in v3.0.0</summary>

![The v3.0.0 CLI with the previous llama.cpp logo](media/cli/v3.0.0.png)

[Current interface](README.md#command-line) · [CLI examples](docs/cli-examples.md)

</details>

## Swift support in earlier releases

| Release | Feature | Details |
| --- | --- | --- |
| [v2.3.0](https://github.com/biscet/ThunderLLM/releases/tag/v2.3.0) | [External MTP](docs/swift-volta.md#external-mtp) | Attach a local draft with `--mtp-gguf draft.gguf --draft-ids vocab.bin`. The loader replaces 22 dense tensors in the draft block in memory. Keep both original Standard shards. |
|  | [Faster verification](docs/swift-volta.md#upgrading-to-v230) | Add `--optimize-mtp` to a Standard launch with compact draft IDs. The server can reuse repeated text, select a draft token directly on the V100 and transfer fewer scores for eligible sampling settings. |
|  | [Paired V100 runs](docs/benchmarks/swift-volta-v23.md) | With a tuned draft and the new runtime paths, decode rose from **215.34 to 223.75 tokens/s** across 48 Russian prompts and from **151.47 to 220.96** on seven requests with penalties. All 250 comparison pairs matched on the observed output and reasoning checks. |
| [v2.2.1](https://github.com/biscet/ThunderLLM/releases/tag/v2.2.1) | [Fast with one local LoRA](docs/swift-volta.md#fast-with-one-lora) | Use `--fast --lora FILE.gguf` to apply one correction at scale 1.0. The profile checks the file and rejects stacked adapters. The v14 measurements used no correction. |
| [v2.2.0](https://github.com/biscet/ThunderLLM/releases/tag/v2.2.0) | [Volta v14](docs/swift-volta.md#upgrading-to-v220) | With Russian guidance, Standard decoded **247.02 tokens/s** and reproduced all 79 v13 answers. Fast converted 130 F16 projections to Q8_0 and reached **268.58 tokens/s**. |
|  | [Cold prefill and MTP](docs/benchmarks/swift-volta-v14.md) | Standard read 56,524 tokens in **21.19 s**, Fast in **21.32 s**. MTP can reuse matching suffixes or shortlist vocabulary blocks. The target checks the full vocabulary. |
|  | [Answer review](docs/benchmarks/swift-volta-v14.md#answers-and-reasoning) | Fast passed 54/54 automated checks and Standard passed 53/54. A separate review of 24 Russian writing pairs favored Standard in six and Fast in one. |
| [v2.1.0](https://github.com/biscet/ThunderLLM/releases/tag/v2.1.0) | [Q4-VOLTA](https://huggingface.co/biscet/Qwen4-35B-A3B-Q4-VOLTA) | The `swift-512k` profile recognizes the released GGUF name and converts the F16 output head to Q8_0 in memory. Keep the existing shards and remove the old name override. |
|  | [Swift on a V100](docs/benchmarks/swift-volta-v13.md) | The v13 development build decoded **233.64 tokens/s** with Russian guidance and **227.66 tokens/s** with the original template. That is a **13.12%** and **12.76%** gain over v11 on the same fixed-length tasks. Including input processing and local HTTP, the rates were 201.88 and 203.83 tokens/s. |
|  | [CUDA and MTP](docs/swift-volta.md#switching-kernel-sets) | The V100 combines attention operations, reuses expert weights and packs five draft projections. Small metadata writes can share a transfer. Prefix reuse stays enabled. |
|  | [Upgrade and verification](docs/swift-volta.md#upgrading-to-v210) | Rebuild the server and its libraries together. Set `THUNDER_SWIFT_VOLTA_V21=0` to select the v2.0 kernels. The [CUDA suite](tests/swift-volta/v21/compare.sh) compares 49 cases byte for byte. |
| [v2.0.1](https://github.com/biscet/ThunderLLM/releases/tag/v2.0.1) | [Swift KV cache](docs/swift-volta.md#run) | Both chat templates in `swift-512k` now reuse matching prompt prefixes by default. Update the profile, restart the server and remove any client override that sets `cache_prompt` to `false`. |
|  | Cache hits | Read `usage.prompt_tokens_details.cached_tokens` in the response. For streaming, set `stream_options.include_usage` to `true`. The first request after a restart starts with an empty cache. |
| [v2.0.0](https://github.com/biscet/ThunderLLM/releases/tag/v2.0.0) | [Swift-Qwen4 on Volta](docs/swift-volta.md) | The `swift-512k` profile uses the new CUDA paths with either chat template. Set `THUNDER_SWIFT_VOLTA_V2=0` before launch to keep the previous kernel selection. |
|  | Expert routing | The V100 prepares shared expert projections while selecting local experts. The gate and down projections reuse inputs across more output rows. |
|  | Four-position MTP verification | Fused kernels read recurrent state, update the attention index, and write rotated keys and values to the Q8_0 cache. The target still verifies proposals with its full vocabulary. |
|  | [Decode measurements](docs/swift-volta.md#v200-measurements) | Two runs of 12 fixed-length tasks on Swift-Qwen4-35B-A3B Q4_K_M averaged **200.92 tokens/s** with the original template and **206.27 tokens/s** with Russian guidance. The rates exclude prompt processing and vary with the workload. |
|  | [CUDA tests](tests/swift-volta/v2/compare.sh) | 23 synthetic tests compare binary outputs between kernel selections. A separate model check matched all 79 answers and reasoning hashes against the previous optimization stage. |
|  | Shared libraries | The libllama and libllama-common SONAME major version is now 2. Rebuild applications that link to these libraries and use a matching set of binaries. |
