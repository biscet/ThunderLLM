# Переменные окружения профилей CUDA

[English](environment.md) · **Русский** · [Флаги запуска](../README.ru.md#профили-cuda) · [Профили](README.md)

В восьми JSON-профилях заданы 62 разные переменные. Таблицы показывают значения, которые профиль передаёт серверу. Прочерк означает, что профиль не задаёт переменную. Настройки, зависящие от аргументов запуска, перечислены отдельно.

Чтобы увидеть итоговые `command` и `environment_overrides`, запустите [скрипт](launch.py) с нужными файлами без `--execute`. При запуске он отбрасывает унаследованные `LLAMA_ARG_*` и `QWEN38_*`, а для Nano также `THUNDER_NEMO_*`. Значения из профиля имеют приоритет. Для проверки одного параметра используйте команду и окружение из плана напрямую.

## Общие настройки

Все профили задают `CUDA_DEVICE_ORDER=PCI_BUS_ID`. По аргументу `--devices` скрипт формирует `CUDA_VISIBLE_DEVICES` и перед запуском заменяет индексы на проверенные UUID. Повторяемый ключ `--library-dir` добавляет каталоги в начало `LD_LIBRARY_PATH`.

## Qwen4, Swift и DFlash2

`THUNDER_QWEN4_RESIDENT=1` требует закреплённой памяти хоста для таблицы PLE и размещения экспертов на CUDA. Профиль DFlash2 хранит PLE на втором GPU и убирает эту переменную. [Режимы работы ядер](../research/validation/volta-dflash2.md#runtime-switches)

| Переменная | [256K](qwen4-256k.json) | [512K Vision](qwen4-512k-vision.json) | [256K DFlash2](qwen4-256k-dflash2.json) | [Swift 512K](swift-512k.json) |
| --- | ---: | ---: | ---: | ---: |
| `GGML_CUDA_ROUTER_GRID` | 1 | 1 | 1 | 1 |
| `GGML_CUDA_SM70_MOE_DOWN` | – | – | 1 | 1 |
| `GGML_CUDA_SM70_QSA_VMAX` | – | – | – | 1 |
| `GGML_CUDA_VOLTA_GRAPH_REPLAY` | – | – | – | 1 |
| `LLAMA_DFLASH_DEV` | – | – | 1 | – |
| `QWEN38_DFLASH2_NO_RAW_COPY` | – | – | 1 | – |
| `THUNDER_MTP_REUSE_ACCEPTED` | – | – | – | 1 |
| `THUNDER_QWEN4_RESIDENT` | 1 | 1 | – | 1 |
| `THUNDER_SWIFT_VOLTA` | – | – | – | 1 |

### Дополнительные настройки Swift

Ключ `--fast` переключает `THUNDER_SWIFT_FAST` с `0` на `1`. Пути из `--draft-ids` и `--mtp-gguf` передаются через `THUNDER_SWIFT_DRAFT_IDS` и `THUNDER_SWIFT_MTP_GGUF`.

В режиме Standard ключ [`--optimize-mtp`](../docs/swift-volta.md#how-optimized-mtp-works) с подходящим `--draft-ids` устанавливает шесть переменных в `1`. `THUNDER_SWIFT_LOOKUP15` · `THUNDER_SWIFT_COMPACT16` · `THUNDER_SWIFT_BANS17` · `THUNDER_SWIFT_BUDGET17` · `THUNDER_SWIFT_PEN17` · `THUNDER_SWIFT_SOFT18`

[Выбор набора ядер](../docs/swift-volta.md#switching-kernel-sets) зависит от `THUNDER_SWIFT_VOLTA_V2`, `THUNDER_SWIFT_VOLTA_V21` и `THUNDER_SWIFT_VOLTA_V22`.

## Qwen3.8 27B

`QWEN38_DFLASH_TAIL_PREFILL` сокращает обработку длинного текстового запроса черновиком при пустом кэше. `QWEN38_DFLASH2_NO_RAW_COPY` позволяет пропустить копирование исходных логитов черновика на CPU. [Профиль 131K](README.md#qwen38-27b-q6_k-with-dflash2)

| Переменная | [qwen131k](qwen131k.json) |
| --- | ---: |
| `QWEN38_CANONICAL_VERIFY_ATTN` | 1 |
| `QWEN38_CANONICAL_WIDE` | 1 |
| `QWEN38_DFLASH2_NO_RAW_COPY` | 1 |
| `QWEN38_DFLASH_N_PROBS` | 1 |
| `QWEN38_DFLASH_TAIL_PREFILL` | 1 |
| `QWEN38_FAST_TOP1` | 1 |
| `QWEN38_LONG_HEAD_ROWS` | 1 |
| `QWEN38_WIDE_MMVQ_FOUR_WARPS` | 1 |

## GLM 5.3 Flash

[Профиль glm98k](glm98k.json) задаёт `GGML_SCHED_DEBUG=0`.

## Mistral 5 Nano

Оба профиля включают проверку совпадения весов для совместного использования тензоров MTP и выборку нужных строк KV. [Описание оптимизаций Nano](../docs/mistral-nano.md#runtime-details)

| Переменная | [Q3](mistral-nano-256k-q3.json) | [Q4](mistral-nano-256k-q4.json) |
| --- | ---: | ---: |
| `GGML_CUDA_NANO_IQ3` | 6 | – |
| `GGML_CUDA_VOLTA_GRAPH_REPLAY` | 1 | – |
| `THUNDER_NEMO_ACT` | 1 | – |
| `THUNDER_NEMO_ACT_Q8` | 1 | – |
| `THUNDER_NEMO_CONV` | 1 | – |
| `THUNDER_NEMO_GATES` | 1 | – |
| `THUNDER_NEMO_GATE_F32` | 1 | – |
| `THUNDER_NEMO_GATHER` | 1 | 1 |
| `THUNDER_NEMO_GATHER_F16` | 1 | – |
| `THUNDER_NEMO_GDN` | 2 | – |
| `THUNDER_NEMO_GROUP` | 1 | – |
| `THUNDER_NEMO_GROUP_Q8` | 1 | – |
| `THUNDER_NEMO_INDEX_CHUNK` | 1 | – |
| `THUNDER_NEMO_INDEX_DECODE` | 1 | – |
| `THUNDER_NEMO_INDEX_FAST` | 1 | – |
| `THUNDER_NEMO_INDEX_GATHER` | 1 | – |
| `THUNDER_NEMO_INDEX_PAIR` | 1 | – |
| `THUNDER_NEMO_INDEX_STRIDE` | 1 | – |
| `THUNDER_NEMO_INDEX_TILE` | 3 | – |
| `THUNDER_NEMO_INDEX_TOPK` | 1 | – |
| `THUNDER_NEMO_INPLACE_RS` | 1 | – |
| `THUNDER_NEMO_IQ3_LOAD` | 1 | – |
| `THUNDER_NEMO_LOGITS` | 1 | – |
| `THUNDER_NEMO_MMQ_COMPACT` | 1 | – |
| `THUNDER_NEMO_MTP2` | 1 | – |
| `THUNDER_NEMO_MTP_PREFIX` | 1 | – |
| `THUNDER_NEMO_MTP_PREFIX2` | 1 | – |
| `THUNDER_NEMO_MTP_SHARE` | 1 | 1 |
| `THUNDER_NEMO_MTP_TOP1` | 1 | – |
| `THUNDER_NEMO_MV_GROUP` | 1 | – |
| `THUNDER_NEMO_NORM` | 1 | – |
| `THUNDER_NEMO_PAD` | 1 | – |
| `THUNDER_NEMO_Q8` | 1 | – |
| `THUNDER_NEMO_Q8_FIXED` | 1 | – |
| `THUNDER_NEMO_Q8_MULTI` | 1 | – |
| `THUNDER_NEMO_QKNORM` | 1 | – |
| `THUNDER_NEMO_QK_PACK` | 1 | – |
| `THUNDER_NEMO_RANGE` | 1 | – |
| `THUNDER_NEMO_REDUCE` | 1 | – |
| `THUNDER_NEMO_ROUTER` | 1 | – |
| `THUNDER_NEMO_ROUTER_LOOP` | 1 | – |
| `THUNDER_NEMO_ROWS` | 1 | – |
| `THUNDER_NEMO_SINGLE_SCHED` | 0 | 1 |
| `THUNDER_NEMO_STREAM_LOAD` | 1 | 1 |
| `THUNDER_NEMO_TOPK_DECODE` | 1 | – |

## Дополнительные режимы

Эти параметры задаются отдельно от таблиц профилей. Экспериментальные режимы Vision и Decision по умолчанию отключены и могут влиять на ответы.

| Компонент | Настройка |
| --- | --- |
| [Qwen3VL на V100](../research/validation/volta-vision-decision.md#source-and-eligibility) | `GGML_CUDA_VOLTA_D72_FA=1` включает D72 для подходящего изображения. Для пакета до четырёх одинаковых по размеру изображений нужны режим `2`, `LLAMA_VISION_BATCH=1` и Flash Attention. |
| Проектор | `LLAMA_VISION_BF16_PRECONVERT=1` разрешает преобразование подходящих матриц BF16 в F16 после численной проверки. |
| [Decision](../research/validation/volta-vision-decision.md#decision-isolation) | `LLAMA_NONCAUSAL_PACK_EQUAL=1` разрешает совместную обработку независимых запросов одинаковой длины для поддерживаемых моделей. |
| [Мост LibreChat](../integrations/librechat/README.md) | `THUNDER_BRIDGE_PORT` задаёт порт моста (1235), `THUNDER_SERVER_HOST` и `THUNDER_SERVER_PORT` указывают на сервер (по умолчанию локальный, порт 1234). |
