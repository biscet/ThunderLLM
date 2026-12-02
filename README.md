# ThunderLLM

ThunderLLM is a downstream of llama.cpp for inference on Volta and mixed NVIDIA systems. Build it from the repository root to obtain `llama-server`, `llama-cli` and `llama-quantize`. Existing clients use the same GGUF files and OpenAI-compatible HTTP routes.

## Get the runtime

`runtime` is the default branch and the only branch used for development. Copy the HTTPS or SSH URL from the repository's **Code** menu and set `REPOSITORY_URL` to that value. These commands create a runtime-only clone.

```sh
git clone --branch runtime --single-branch --no-tags "$REPOSITORY_URL" ThunderLLM
cd ThunderLLM
```

The old `main`, the `research/*` branches and their release assets are private research archives. They contain original logs and machine-specific records. An ordinary clone can fetch those historical branch references as well.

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

## Run the CPU checks

From the repository root, build the test binaries and run the argument parser, chat template and server component tests. This uses a separate build directory from the CUDA build.

```sh
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF \
  -DGGML_METAL=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build-cpu --parallel --target llama-server test-arg-parser test-chat-template test-server-component
ctest --test-dir build-cpu --output-on-failure -R '^test-(arg-parser|chat-template|server-component)$'
THUNDER_SERVER_HELP_BINARY="$PWD/build-cpu/bin/llama-server" python3 -m unittest discover -s profiles
python3 -m unittest discover -s research/harness/tests
```

To exercise two-slot prefix reuse end to end, use the CPU server with the [LibreChat regression test and its small public fixture](integrations/librechat/README.md#check-native-prefix-reuse-on-cpu).

## Upstream and maintenance

The `runtime` branch descends directly from ggml-org/llama.cpp revision `abca6920035ed77c1d80eaf23d066e9d3a7c5b23`. To inspect later upstream changes in a fresh clone, add the upstream remote and compare against that revision.

```sh
git remote add upstream https://github.com/ggml-org/llama.cpp.git
git fetch upstream master
git log --oneline abca6920035ed77c1d80eaf23d066e9d3a7c5b23..upstream/master
```

The V100 and EAGLE4 imports, revisions and compatibility decisions are documented in the [integration notes](V100-INTEGRATION.md). Third-party automation definitions are retained under `.github/upstream-workflows/`. Historical private research is indexed by branch and commit in the [research archive](research/README.md).

The combined V100 source carries GPL-3.0. The original llama.cpp MIT notice and additional third-party notices accompany the code. [License](LICENSE) · [Component licenses](licenses/README.md).
