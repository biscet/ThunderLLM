![ThunderLLM](media/thunderllm.svg)

**English** · [Русский](README.ru.md) · [API](tools/server/README.md) · [GPL-3.0](LICENSE)

Run GGUF models locally on Volta and mixed NVIDIA GPUs. ThunderLLM builds on llama.cpp and includes an OpenAI-compatible HTTP server, a CLI and a quantizer.

## What the fork adds

ThunderLLM builds on llama.cpp revision `abca6920`. It combines the NVIDIA V100 backend from llama.cpp-v100 and EAGLE4 from cafe-llama.cpp with changes for Qwen, GLM, mixed-GPU serving and LibreChat. [Upstream base](https://github.com/ggml-org/llama.cpp/commit/abca6920035ed77c1d80eaf23d066e9d3a7c5b23) · [Source history and credits](docs/thunderllm-runtime.md)

### Models and hardware configurations

| Feature | Behavior |
| --- | --- |
| Qwen4 35B A3B on one 32 GiB V100 | The `qwen4-256k` profile runs both UD-Q4_K_M shards with 262,144 input tokens and room for 512 output tokens. Experts, token embeddings and both Q8_0 KV caches stay on the GPU. CUDA pins the 10.73 GiB per-layer n-gram embedding table (PLE) in host RAM. The draft uses the MTP block in the model. [Profile and hardware measurements](profiles/README.md#qwen4-35b-a3b-ud-q4_k_m-on-a-32-gib-v100) |
| Qwen4 512K with vision | `qwen4-512k-vision` configures one slot for 524,288 input tokens plus 512 output tokens. The V100 runs the model and MTP. The RTX 3060 runs the vision projector. The launcher accepts a cgroup swap limit of up to 8 GiB. Published full-prompt measurements cover up to 256K. [512K configuration](profiles/qwen4-512k-vision.json) · [Measured depths](profiles/README.md#verification-on-sm70) |
| Qwen3.8 27B Q6_K with DFlash2 | The target layers run on the V100. The RTX 3060 holds the token embeddings, vision projector and most of the draft model, which proposes up to five tokens per round. Two slots share a 147,456-token F16 KV pool, with a 131,072-token limit per slot. [Placement and launch command](profiles/README.md#qwen38-27b-q6_k-with-dflash2) |
| GLM 5.3 Flash Q5_K_M | A single V100 serves a 98,304-token slot with F16 KV. The profile pairs a direct-answer template with greedy decoding. A static Extra 1B n-gram lookup cache proposes up to two tokens per round. [GLM configuration](profiles/README.md#glm-53-flash-q5_k_m-with-n-gram-speculation) |
| Qwen3.8-Flash-Next on multiple V100s | The integrated llama.cpp-v100 guide includes a 262,144-token text configuration for UD-Q4_K_XL with a shared MTP draft. It documents expert placement and host-memory requirements for two and six 16 GiB V100s, with measurements from the donor project. [Hardware requirements and commands](docs/v100/moe-2.0.0.en.md) |

### Volta kernels and long-context attention

| Feature | Behavior |
| --- | --- |
| Quantized matrix multiplication | SM70 dispatch selects small-batch kernels for Q8_0 and K-quants, a four-warp path for eligible wide matrix-vector products, and fused gate/up projections for mixed Q5_K and Q6_K weights in either order. The CUDA graph recognizes compatible operations and fuses them. [V100 integration](V100-INTEGRATION.md) · [Mixed-quantization kernels](ggml/src/ggml-cuda/mixed-ffn-sm70.cuh) |
| Weight conversion | Volta kernels group or pack reads and writes when converting eligible Q2_K through Q6_K and MXFP4 weights to F16. The loader can also convert BF16 weights to F16 on devices without native BF16 support and clamps finite values that exceed the F16 range. [CUDA conversions](ggml/src/ggml-cuda/convert.cu) · [Weight loader](src/llama-model-loader.cpp) |
| Grouped-query attention | Qwen3.8 has dedicated SM70 paths for prefill with 256-dimensional heads and for verifying several draft tokens against a long KV history. The dispatcher selects head grouping, KV splits and row order for the query shape, including tuned grouped-query prefill for 768 and 1,024 rows. [Attention dispatcher](ggml/src/ggml-cuda/fattn.cu) · [D256 prefill](ggml/src/ggml-cuda/fattn-sm70-d256.cu) |
| Qwen4 sparse attention | The indexer selects blocks of keys for attention. The CUDA kernels support 8 query heads per KV head in the released 35B A3B model as well as the earlier 12-to-1 layout. Raw indexer keys survive speculative rollback across a pool boundary. [QSA kernels](ggml/src/ggml-cuda/qsa.cu) · [Qwen4 source review](profiles/qwen4-source-review.json) |
| Recurrent and expert layers | The backend adds chunked Gated Delta Net prefill, fused normalization, expert scaling and fused expert SwiGLU. The Qwen4 prefill path handles interleaved IQ4_XS expert weights. Its optional F32 router uses one CUDA block per expert row for one to four tokens and preserves the order of top-8 selection and expert dispatch. [Integration notes](V100-INTEGRATION.md) · [Router and expert checks](profiles/README.md#verification-on-sm70) |

### GPU placement and host memory

| Feature | Behavior |
| --- | --- |
| Work across several GPUs | The V100 backend distributes tensor operations, sequence rows and experts across devices. Its planner accounts for GPU topology and host NUMA nodes. The scheduler stages microbatches and transfers, with a push all-reduce path for supported GPU links. [V100 backend](V100-INTEGRATION.md) · [Placement planner](common/fit.cpp) |
| Models with more experts than fit in VRAM | The expert store keeps frequently used experts in VRAM and streams the remaining weights from host memory for GPU computation. `--dump-expert-routing` records per-layer counts for placement on a later `--expert-profile` run. `--dump-routing-trace` records per-token selections. `llama-moe-route-stats` counts prefill and decode routing separately. [Routing statistics](tools/moe-route-stats/moe-route-stats.cpp) · [Expert routing guide](docs/v100/moe-2.0.0.en.md#expert-routing-profile) |
| PLE placement | With `THUNDER_QWEN4_RESIDENT=1`, loading fails if the PLE table is pageable or the experts land outside CUDA device memory. In automatic placement mode, the planner can instead read just the required PLE rows from the GGUF shard. The reader deduplicates reads and uses direct I/O where supported. [Residency check](src/llama-model.cpp) · [Row reader](src/llama-ple-reader.h) |
| Vision projector and draft placement | `--mmproj-device` accepts a list of GPUs. The MTMD loader can split projector weights across them or place the projector on one card. `--fit-mmproj` lets the planner reserve projector memory. Target and draft tensor overrides can put selected projections on different cards. [Command-line options](common/arg.cpp) · [V100 + RTX example](profiles/qwen131k.json) |

### Speculative decoding and model support

| Feature | Behavior |
| --- | --- |
| Native Qwen4 multi-token prediction | The target and MTP draft exchange hidden states on the GPU. Compatible draft heads can borrow the target embeddings and output head. `--spec-draft-window` sets how much history the draft sees, with zero selecting the full context. Both Qwen4 profiles propose up to three tokens per round. [Speculative drivers](common/speculative.cpp) · [Qwen4 settings](profiles/qwen4-256k.json) |
| DFlash2 on long prompts | For eligible cold text prompts the target reads the entire input, while the draft processes only the tail it will need. Inputs with media or a partially cached prefix use full draft prefill. The Qwen3.8 profile also skips an unused host copy of raw draft logits and enables a fast path for reporting the top token’s probability. [Server implementation](tools/server/server-context.cpp) · [Profile switches](profiles/qwen131k.json) |
| DFlash feature transport | The V100 driver maps target hidden-state rows to draft tokens by sequence and position when requests share a batch. When capture triggers another graph reservation, the scheduler reuses the existing pipeline stages if their count matches. [Draft driver](common/speculative.cpp) · [Graph reservation](src/llama-context.cpp) |
| Verification and sampling | The backend can return top-k candidates from each vocabulary shard. Compatible verification batches then transfer only those candidates. The V100 speculative path also supports device sampling and rejection of probabilistic drafts. [Logits API](include/llama.h) · [Sampler](common/sampling.cpp) |
| EAGLE4 chain drafting | `--spec-type draft-eagle4` loads a matching draft GGUF. The port handles model metadata, feature normalization and an optional low-rank output head, then verifies a single chain of proposed tokens. [EAGLE4 usage and port scope](V100-INTEGRATION.md#eagle4-usage) |
| Whittle EAGLE3 prototype | The converter and `llama-whittle-eagle3-capture` expose the native attention features of the 40-block Qwen4 experimental model. The utility writes features from layers 2, 20 and 37 and the final mixer for draft-model work. [Capture utility](tools/whittle-eagle3/capture.cpp) |
| GLM5Next | The graph fixes the shape of pooled-key indices, exposes selected layer inputs for DFlash, applies LoRA to the output head and uses a router normalization epsilon of `1e-20`. The n-gram cache draft honors the requested depth and supports rollback. [GLM graph](src/models/glm5-next.cpp) · [Runtime changes](docs/thunderllm-runtime.md) |

### Server, KV reuse and LibreChat

| Feature | Behavior |
| --- | --- |
| Cross-slot prefix reuse | With unified KV, the server can reuse a longer matching text prefix from another slot if it has a compatible checkpoint and LoRA configuration. Slot files can save and restore checkpoints, draft state and speculative state. [Slot and checkpoint handling](tools/server/server-context.cpp) |
| Concurrent prompt processing | `--prefill-pace` limits the fraction of time spent processing new prompts while another request generates tokens. Operators can trade time to first token on new requests against interruptions to an active reply. [Server option](common/arg.cpp) |
| Qwen4 chat and tool calls | The converter recognizes released Qwen4 checkpoints. The bundled Jinja template and parser handle compact `<think>` blocks, continued assistant messages and Qwen4 tool-result turns. The API accepts `off` as an alias for `none` in `reasoning_effort`. [Chat template](models/templates/Qwen4-35B-A3B.jinja) · [Parser tests](tests/test-chat.cpp) |
| LibreChat slot scheduling | The optional integration for LibreChat v0.8.8 sends one interactive client’s turns to slot 0. Memory updates and title generation wait for a quiet interval and use slot 1, preserving the chat prefix. The included CPU test checks the slot order and the actual number of reused tokens through the HTTP bridge. In the recorded run the follow-up reused 154 of 210 prompt tokens. [Setup](integrations/librechat/README.md#prefix-reuse-and-helper-scheduling) · [CPU test result](research/validation/README.md#model-tools-and-clients) |
| Context budgets, streaming and tools | The Qwen bridge counts the formatted request on the native server, caps reply and reasoning budgets, and handles streamed responses, cancellation and reasoning replay. The client patch counts historical reasoning, keeps tool calls with their results during pruning, and supports deferred MCP tools and permission-scoped first-turn search. [Bridge and client integration](integrations/librechat/README.md) |

### Launch, diagnostics and reproducible measurements

| Feature | Behavior |
| --- | --- |
| Checked launch commands | `profiles/launch.py` prints the exact command and environment for the four bundled profiles. On execution it checks pinned artifact hashes, GPU identity, compute capability and active clients. The Qwen4 profiles also check free VRAM, available host RAM and cgroup swap limits. V100 container build files and an AC922 deployment guide are included. [Launcher](profiles/launch.py) · [Deployment guide](docs/v100/ai-deploy.en.md) |
| Model evaluation tools | `thunder-quantize-copy` encodes FP32 rows in GGML formats. `thunder-score-gold` scores reference continuations and stop tokens. `thunder-trace-weights` lists tensors reached during graph execution. Standalone probes compare logits, recurrent state, attention output and top-1 probabilities. [Native utilities](docs/thunderllm-runtime.md#native-evaluation-utilities) · [Regression probes](research/probes/README.md) |
| Qwen4 long-context benchmark | The harness checks uncached token counts, key retrieval, draft activity and repeated output IDs. In one cold 262,144-token run on a V100, the tuned profile reduced prefill from 165.90 to 126.18 seconds versus the working ThunderLLM baseline. Counting decode went from 111.3 to 106.1 tokens/s. [Method and measurements](profiles/README.md#verification-on-sm70) |
| Backend regression tests | A separate V100 numerical suite exercises grouped attention, expert routing (including 24 experts), quantized weights and fused operators. Focused tests cover IQ4_XS SwiGLU, the router grid, the PLE row reader, KV rings, NUMA placement and scheduler stages. [Integration checks](V100-INTEGRATION.md) · [Test sources](tests) |
| Historical experiments | Five paired datasets cover V100 versus mixed-GPU placement, cold versus warm prefixes, one versus two slots, DFlash2 and CUDA Graphs. The archive maps nine studies to 37 experimental patches tied to their original builds and kept outside the default build. [Benchmark tables and patch archive](research/README.md) · [Runtime validation](research/validation/README.md) |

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

For CPU, replace both CUDA options with `-DGGML_CUDA=OFF -DGGML_METAL=OFF`.

[LibreChat setup](integrations/librechat/README.md) · [Build checks](research/validation/README.md) · [Runtime internals](docs/thunderllm-runtime.md) · [Benchmarks](research/README.md) · [Third-party licenses](licenses/README.md)
