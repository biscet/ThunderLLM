# ThunderLLM runtime sources

ThunderLLM builds through the llama.cpp CMake project. It keeps the llama API, GGUF model format and upstream executable names. The downstream commits are based directly on the upstream Git history.

| Input | Integrated code or reference |
| --- | --- |
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/commit/abca6920035ed77c1d80eaf23d066e9d3a7c5b23) | Base revision `abca6920035ed77c1d80eaf23d066e9d3a7c5b23`. |
| [llama.cpp-v100](https://github.com/1115714829/llama.cpp-v100/tree/7e60da8311e34819b336937fd91284bdca317867) and [cafe-llama.cpp](https://github.com/quimmedes/cafe-llama.cpp/tree/37025cc90480b0250b5d45e3a723b2721c8d893c) | V100 graph and kernels, multi-GPU scheduling and vision, EAGLE4 chain drafting. The integrated base has Git tree `216ea163995f3912095cbdaefd420be63f88de8c`. See [the source integration notes](../V100-INTEGRATION.md). |
| Qwen 131K runtime source archive | SHA-256 `cd77de629d075ac3fd7c51eb0b6364793514a6872a215ef97c560ac013835c53`. Applied source layers `resident`, `mixed`, `request`, `dispatch-fixed`, `headrows-wide` and optional `prefill`. The layers supply tensor residency overrides, mixed Q5_K/Q6_K gate/up fusion, long-context SM70 attention, request defaults, raw top-1 probabilities and DFlash2 tail prefill. |
| Qwen follow-up patches | Actual media guard for text-only DFlash2 tail, optional omission of raw draft-logit host copies, four-warp wide MMVQ, GQA prefill order for 768/1024 rows, and a scheduler reserve guard for repeated DFlash reservations. Both media-bearing and partially cached prompts keep the normal draft prefill path. |
| GLM5Next runtime sources | Merged pooled-key index shape and DFlash layer capture (source SHA-256 `e8be287b690ff2f66b4cb3fd6033dd523cefa0bf1b13eea198b098ac9c3f72a5`), router epsilon (`d7acc0b4824d503755ea9ec7668e74bfe4587e2f6d0f0635e646bbb338a3de36`), and output-head LoRA (`362b9440fbd2be24b742eec4263587a5ba94308d37ddbed01574b12f39918cec`). The n-gram cache depth and rollback patch has SHA-256 `76dc3e2f7bbcbf278d2d2f2e78ea04590f83af7e8a00af3479e80aa1c610c66b`. Native backend tests include 24-expert top-k router shapes. |
| Whittle EAGLE3 prototype | Feature capture, converter metadata, additional tensor-override GPU backend and `llama-whittle-eagle3-capture` ported from the work based on upstream revision `52975342ff6b85127ff31930d39e36725fd08809`. The qwen4exp graph keeps sequence-parallel gather before native attention feature capture. The prototype samples layers 2, 20, 37 and the final mixer of the 40-block model. |
| [Volta K-quant conversion](https://github.com/mistrjirka/llama.cpp/commit/67fb99911b2d80845276e6ec0e048a7711b052a6) and [MXFP4 conversion](https://github.com/mistrjirka/llama.cpp/commit/28f085911f94f56a91485bdcb3c2dcfb3acaa87f) | Packed and grouped conversion paths for eligible Volta weights. The upstream MIT license is in [licenses/LICENSE-llama.cpp](../licenses/LICENSE-llama.cpp). |
| [Volta Vision and Decision](https://github.com/mistrjirka/llama.cpp/commit/9af35ec5abb6ebd23fe8356a2796411f59f440be) | Qwen3VL D72, checked BF16 conversion, small-image batches, Perplexity protocol v4 and independent Qwen35 decisions. See [eligibility and measurements](../research/validation/volta-vision-decision.md). |
| Qwen4 QSA pool reuse | Rebuild changed pool entries and retain a checked prefix for each eligible sequence. See [the initial CPU measurements](../research/validation/qwen4-qsa.md) and [the follow-up on GPU reconstruction and checked MTP sampling](../research/validation/qwen4-decode.md). |
| [NInfer Volta](https://github.com/drcain1/ninfer-volta/tree/ccad49ba1236aeff0fc82e5d806bde1aa9250775) | Adaptations for GGUF include the SM70 MoE down projection, QSA V scale reduction, CUDA graph replay and MTP hidden-row reuse. See [switches and DFlash2 results](../research/validation/volta-dflash2.md), the [standalone value-cache experiment](../tools/thunderllm/experiments/volta-kv/README.md) and [Apache-2.0 license](../licenses/LICENSE-ninfer-volta). |
| [Mistral 5 Nano](mistral-nano.md#origins) | NemoChonk GGUF conversion and loading, recurrent rollback, external MTP and sparse attention. ThunderLLM adds [Q3 and Q4 placement](../profiles/README.md#mistral-5-nano-95b-a7b-preview-at-256k) and [CUDA kernel comparisons](../tests/mistral-nano/check.sh) on SM70 and SM86. |

### Alternative implementations

The [small-query Volta MMA patch](../research/variants/whittle/volta-small-attention.patch) targets `52975342ff6b85127ff31930d39e36725fd08809` and derives from [anyei/llamacpp-v100](https://github.com/anyei/llamacpp-v100/tree/d6c02899a83c175fc3e56f3b07c6da0f4b6e5ee3). It supplies an alternative short-query attention dispatcher. The integrated dispatcher uses the Qwen canonical verifier and grouped attention. The archive preserves the prototype with its matching base and MIT license.

The [Windows single-root Qwen reasoning patch](../research/variants/windows-qwen/qwen-native-reasoning-b10809.patch) targets llama.cpp `5266f24da75dc449bd56cbed7addb9c8e4a6a73e` (`b10809`). Its server and chat-parser types predate the current parser. Apply each archived patch in a checkout of its stated revision.

### Native evaluation utilities

Build the optional programs explicitly.

```sh
cmake --build build --target thunder-quantize-copy thunder-score-gold thunder-trace-weights
```

- `thunder-quantize-copy` reads a stream of native-endian binary frames from stdin. Each starts with three signed 64-bit integers (GGML type, rows, columns), followed by row-major FP32 values. Each output frame starts with the unsigned 64-bit byte count followed by GGML-encoded rows. This interface is for trusted local tools using the same byte order. The quantizer accepts supported GGML types with valid block alignment that can be encoded without an importance matrix.
- `thunder-score-gold MODEL.gguf SUITE.json OUTPUT.json [STOP_ID ...]` evaluates reference continuations with teacher forcing. Input is a JSON array with `id`, `domain`, `prompt` and `answer` on each row. Output includes answer length, summed and mean negative log likelihood, stop loss and count of exact top-1 matches before the stop. Each answer includes one terminal position scored against the combined probability of the supplied stop IDs. The historical GLM defaults are `154820 154827 154829`. Supply the model's terminal IDs for other vocabularies.
- `thunder-trace-weights MODEL.gguf OUTPUT.txt [TOKEN_ID ...]` evaluates one sequence and records unique tensor names reachable from scheduled graph nodes. It includes activations and intermediate tensors. Its default five-token probe uses the historical GLM vocabulary. Explicit token IDs support other vocabularies.
- Scoring and tracing default to `CUDA0` with the original load settings. Set `THUNDER_EVAL_DEVICE=CPU` for an explicit CPU run. Both programs return an error if the requested backend is unavailable.

The native tools were adapted from the GLM weight-copy, gold-scoring and graph-tracing sources. Their original SHA-256 values are respectively `8cef79b83568dbe156a2965465c07b5e48ff5bf57c735cd8c12f81fc4781a9ef`, `66a6fd2369c74a6946d33bdf64f91ce8c6cd44222047c90e847ee4b254838457` and `a4dfa5c9f34a3ec9885940c7b9a5b8f14cd63d0f1223e18e210589c75e8ed252`.
