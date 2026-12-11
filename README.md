![ThunderLLM](media/thunderllm.svg)

**English** · [Русский](README.ru.md) · [API](tools/server/README.md) · [GPL-3.0](LICENSE)

Run GGUF models locally on Volta and mixed NVIDIA GPUs. ThunderLLM builds on llama.cpp and includes an OpenAI-compatible HTTP server, a CLI and a quantizer.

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

## Launch profiles

| Model | Placement | Decoding |
| --- | --- | --- |
| [Qwen4 35B A3B](profiles/README.md#qwen4-35b-a3b-ud-q4_k_m-on-a-32-gib-v100) | V100 32 GiB | 256K input, native MTP, Q8_0 KV and pinned host PLE |
| [Qwen3.8 27B](profiles/README.md#qwen38-27b-q6_k-with-dflash2) | V100 + RTX 3060 | DFlash2, vision, two slots sharing a KV cache |
| [GLM 5.3 Flash](profiles/README.md#glm-53-flash-q5_k_m-with-n-gram-speculation) | V100 | n-gram speculation |

[LibreChat setup](integrations/librechat/README.md) · [Build checks](research/validation/README.md) · [Runtime internals](docs/thunderllm-runtime.md) · [Benchmarks](research/README.md) · [Third-party licenses](licenses/README.md)
