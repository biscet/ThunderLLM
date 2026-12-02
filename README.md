# ThunderLLM

ThunderLLM is a downstream of llama.cpp for inference on Volta and mixed NVIDIA systems. Build it from the repository root to obtain `llama-server`, `llama-cli` and `llama-quantize`. Existing clients use the same GGUF files and OpenAI-compatible HTTP routes.

## Build and run

The CUDA profile targets a V100 and an RTX 3060. It uses CUDA 12.9 with both SM70 and SM86 enabled.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="70-real;86-real"
cmake --build build --parallel --target llama-server llama-cli llama-quantize
build/bin/llama-server --model /path/to/model.gguf --host 127.0.0.1 --port 8080
```

For a CPU build, configure with `-DGGML_CUDA=OFF -DGGML_METAL=OFF` and use the same targets. The running server exposes `/health`, `/v1/models` and `/v1/chat/completions`. [Server API](tools/server/README.md).

## Models and integrations

| Component | Entry point |
| --- | --- |
| Qwen3.8 27B and GLM 5.3 Flash | [Native launch profiles](profiles/README.md) with the recorded Qwen 131K shared-cache layout, RTX DFlash2 placement and GLM 98K n-gram configuration |
| LibreChat | [Client, bridge and slot-reuse integration](integrations/librechat/README.md) for foreground chat, background work, token budgeting and reasoning |
| Model development | [Runtime sources and tools](docs/thunderllm-runtime.md) for GLM routing, output-head adapters, native Whittle capture, quantization and scoring |
| Performance evaluation | [Research index](research/README.md), placement harness, matched measurements and alternative CUDA implementations |

Model Improvement Lab trains and exports adapters and measurements. OboroLabs reads the measurements and compares matched workloads. ML-Docs explains the experiments and publishes the numeric tables in English and Russian.

The [integration checks](research/validation/README.md) cover a real CPU server request, slot reuse, native tools, selected CUDA compilation and client tests.

## Upstream and maintenance

The `runtime` branch descends directly from ggml-org/llama.cpp revision `abca6920035ed77c1d80eaf23d066e9d3a7c5b23`. To inspect later upstream changes in a fresh clone, add the upstream remote and compare against that revision.

```sh
git remote add upstream https://github.com/ggml-org/llama.cpp.git
git fetch upstream master
git log --oneline abca6920035ed77c1d80eaf23d066e9d3a7c5b23..upstream/master
```

The V100 and EAGLE4 imports, revisions and compatibility decisions are documented in the [integration notes](V100-INTEGRATION.md). Third-party automation definitions are retained under `.github/upstream-workflows/`. Historical private research is indexed by branch and commit in the [research archive](research/README.md).

The combined V100 source carries GPL-3.0. The original llama.cpp MIT notice and additional third-party notices accompany the code. [License](LICENSE) · [Component licenses](licenses/README.md).
