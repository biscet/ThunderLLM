# Abliterated LoRA для Qwen4 и Mistral 5 Nano

[English](abliterated-lora.md) · **Русский**

Адаптер меняет склонность модели отказываться от ответа. Он может ослабить защитные механизмы и повлиять на обычные ответы. Используйте базовую модель или совместимую дообученную версию без той же правки.

## Запуск

В ThunderLLM v3.1.0 можно положить адаптер рядом с моделью или её первой частью. Для автоматического выбора сохраните имя файла из таблицы.

| Модель | Архитектура | Имя файла | Ранг | Пар тензоров |
| --- | --- | --- | ---: | ---: |
| Qwen4 35B A3B и Swift 4 | `qwen4exp` | `Qwen4-35B-A3B-abliterated-LoRA.gguf` | 1 | 78 |
| Mistral 5 Nano 95B A7B Preview | `nemochonk` | `Mistral-5-Nano-95B-A7B-abliterated-LoRA.gguf` | 3 | 72 |

Укажите в `MODEL` путь к основной модели или её первой части. Выберите одну команду. Для последней задайте в `ADAPTER` путь к файлу LoRA.

```sh
llama-server -m "$MODEL" --abliterated
llama-cli -m "$MODEL" --abliterated
llama-server -m "$MODEL" --abliterated-lora "$ADAPTER"
```

ThunderLLM читает архитектуру модели из заголовка GGUF и подключает локальную LoRA с коэффициентом 1. Файлы модели остаются без изменений. Чтобы отключить адаптер, перезапустите модель без этих флагов.

Если вы подключаетесь через `llama-cli --server-base`, включите адаптер при запуске сервера. Проверить активные адаптеры можно через `GET /lora-adapters`. В более ранних совместимых сборках используйте `--lora "$ADAPTER"`.

## Профили CUDA

Оба флага работают в профилях `qwen4-256k`, `qwen4-512k-vision`, `qwen4-256k-dflash2`, `swift-512k` и в двух профилях `mistral-nano-256k-*`. Без `--execute` программа показывает команду запуска. Профили Nano требуют конкретные двухчастные GGUF и проверяют их контрольные суммы. Для однофайлового GGUF используйте прямой запуск сервера.

Адаптер действует только на основную модель. Он не меняет веса черновика и проектора. Отдельная корректирующая LoRA для Swift Fast требует `--fast`, а для Abliterated LoRA этот флаг не нужен.

## Подготовка адаптеров

[Инструкция по конвертации](abliterated-lora.md#build-the-adapters-locally) содержит команды для загрузки конкретных ревизий исходных адаптеров. [Конвертер](../scripts/prepare-abliterated-lora.py) сверяет SHA-256 и сохраняет тензоры в FP16 GGUF. Для этого достаточно CPU и исходного адаптера.

| Оригинал | Лицензия |
| --- | --- |
| [Qwen4 от mrfakename](https://huggingface.co/mrfakename/Qwen4-35B-A3B-abliterated-GGUF) | [Apache 2.0](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE) |
| [Nano от OpenUncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored-LoRA) | [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) |
