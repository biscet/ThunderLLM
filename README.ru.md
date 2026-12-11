![ThunderLLM](media/thunderllm.svg)

[English](README.md) · **Русский** · [API](tools/server/README.md) · [GPL-3.0](LICENSE)

ThunderLLM запускает GGUF-модели локально на Volta и на нескольких разных GPU NVIDIA. В основе — llama.cpp. В сборку входят HTTP-сервер с API, совместимым с OpenAI, консольный клиент и утилита квантования.

## Сборка и запуск

Для V100 и RTX 3060 понадобятся CUDA 12.9 и CMake. Укажите путь к своему GGUF-файлу.

```sh
git clone https://github.com/biscet/ThunderLLM.git
cd ThunderLLM
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="70-real;86-real"
cmake --build build --parallel --target llama-server llama-cli llama-quantize
build/bin/llama-server -m /path/to/model.gguf --host 127.0.0.1 --port 8080
```

Проверьте сервер командой `curl http://127.0.0.1:8080/health`. В клиенте укажите базовый адрес `http://127.0.0.1:8080/v1`.

Для сборки на CPU замените обе опции CUDA на `-DGGML_CUDA=OFF -DGGML_METAL=OFF`.

## Профили запуска

| Модель | Видеокарты | Режим |
| --- | --- | --- |
| [Qwen4 35B A3B](profiles/README.md#qwen4-35b-a3b-ud-q4_k_m-on-a-32-gib-v100) | V100 32 GiB | Вход 256K, native MTP, KV в Q8_0, таблица PLE закреплена в RAM |
| [Qwen3.8 27B](profiles/README.md#qwen38-27b-q6_k-with-dflash2) | V100 + RTX 3060 | DFlash2, обработка изображений, два слота с общим KV-кэшем |
| [GLM 5.3 Flash](profiles/README.md#glm-53-flash-q5_k_m-with-n-gram-speculation) | V100 | Спекулятивное декодирование по n-граммам |

[Настройка LibreChat](integrations/librechat/README.md) · [Проверка сборки](research/validation/README.md) · [Устройство рантайма](docs/thunderllm-runtime.md) · [Измерения](research/README.md) · [Лицензии компонентов](licenses/README.md)
