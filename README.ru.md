![ThunderLLM](media/thunderllm.svg)

[English](README.md) · **Русский** · [Что нового](#что-нового) · [Профили](#профили-cuda) · [Флаги CLI](#клиент-и-сервер) · [Сборка и запуск](#сборка-и-запуск) · [API](tools/server/README.md) · [GPL-3.0](LICENSE)

ThunderLLM запускает GGUF-модели на NVIDIA V100 и на связках разных GPU. В основе проекта лежит [llama.cpp b12723](#стандартные-флаги-и-настройки-llamacpp). В сборку входят консольный клиент, сервер с API, совместимым с OpenAI, и утилита квантования.

## Как ThunderLLM ускоряет работу модели

Доступные оптимизации зависят от модели, видеокарты и [профиля запуска](#профили-cuda).

- **Умножение матриц.** ThunderLLM меняет порядок хранения квантованных весов в видеопамяти и подбирает ядра CUDA под размеры матриц.
- **Вычисления на GPU.** Объединение операций сокращает обращения к памяти. Графы CUDA ускоряют повторный запуск тех же вычислений для следующего токена.
- **Несколько видеокарт.** Можно распределить слои модели между GPU или выделить отдельную карту для обработки изображений.
- **Модели с экспертами (MoE).** Часто используемых экспертов можно держать на GPU, а остальных подгружать параллельно с обработкой запроса.
- **Длинные запросы.** Разреженное внимание (QSA) выбирает нужные блоки контекста и повторно использует индексы блоков, которые не изменились.
- **Генерация текста.** При спекулятивном декодировании с MTP или DFlash основная модель может проверить и принять несколько предложенных токенов за один проход.
- **Выбор токена.** GPU может передать процессору короткий список лучших кандидатов. При равных оценках на границе отбора сервер проверяет весь словарь.
- **Диалоги и параллельные запросы.** Сервер может взять совпадающее начало диалога из KV-кэша другого слота. Флаг `--prefill-pace` ограничивает долю времени на новые запросы, пока сервер генерирует ответ.

[Возможности форка](docs/features.ru.md) · [Флаги утилит](#подготовка-моделей-тесты-и-интеграции) · [График скорости Mistral 5 Nano Q3](docs/mistral-nano.md#measured-q3-context-use)

## Командная строка

![Стартовый экран ThunderLLM с моделью Qwen3-0.6B и командами чата](media/cli/launch.png)

[Диалог с моделью](docs/cli-examples.ru.md#диалог-с-моделью) · [Чтение файла](docs/cli-examples.ru.md#чтение-файла) · [Узкий терминал](docs/cli-examples.ru.md#узкий-терминал)

## Флаги ThunderLLM

### Профили CUDA

Скрипт `profiles/launch.py` поддерживает [восемь профилей](profiles/README.md). Без `--execute` он печатает команду сервера и переменные окружения. Для справки добавьте `--help` после названия профиля.

```sh
python3 profiles/launch.py swift-512k --help
python3 profiles/launch.py mistral-nano-256k-q3 --help
```

| Профиль | Параметры и назначение |
| --- | --- |
| Все | `--server FILE` · `--model GGUF` · `--devices IDS`<br>Обязательные параметры. Укажите исполняемый файл сервера, модель или её первую часть и индексы либо UUID карт через запятую. |
| Все | `--port N` · `--library-dir DIR` · `--execute`<br>Порт, каталоги библиотек и запуск после проверки GPU. Для нескольких каталогов повторите `--library-dir`. |
| Qwen4, Swift 4 и Nano | [`--abliterated` или `--abliterated-lora GGUF`](docs/abliterated-lora.ru.md)<br>Подключает локальный адаптер при запуске модели. |
| [`swift-512k`](docs/swift-volta.md#run) | `--mmproj GGUF` · `--ru-template FILE`<br>Проектор обязателен. Русский шаблон можно подключить отдельно. |
| Swift Standard | `--draft-ids FILE` · `--mtp-gguf GGUF` · `--optimize-mtp`<br>Внешний черновик и ускорение MTP включаются независимо. Для каждого нужен подходящий файл ID токенов. |
| Swift Fast | `--fast` · `--lora GGUF`<br>Включает проекции Q8_0. Можно добавить один адаптер с весом 1,0. |
| [`mistral-nano-256k-q3`](profiles/mistral-nano-256k-q3.json) и [`mistral-nano-256k-q4`](profiles/mistral-nano-256k-q4.json) | `--draft-model GGUF` или `--draft GGUF`<br>Включает MTP на V100. Для запуска без черновика пропустите этот параметр. |
| Nano Q3 и Q4 | `--draft-length N` или `--spec-draft-n-max N`<br>Число черновых токенов за шаг. По умолчанию 2 для Q3 и 3 для Q4. |
| Nano Q3 и Q4 | `--tensor-split A,B` · `--cpu-experts BLOCKS`<br>Пропорции для RTX 3060 и V100, затем номера блоков с экспертами на CPU. По умолчанию Q3 использует `13,28` и `none`, Q4 — `10,31` и `18,19,20,23,25`. |
| `qwen4-256k` и `qwen4-512k-vision` | `--mmproj GGUF`<br>Текстовому профилю достаточно общих параметров. Для Vision нужен проектор. |
| `qwen4-256k-dflash2` | `--draft GGUF` · `--draft-length N`<br>Обязателен черновик DFlash2. Допустимая длина 2 или 3, по умолчанию 3. |
| `qwen131k` | `--mmproj GGUF` · `--draft GGUF` · `--log FILE`<br>Укажите проектор, черновик и файл журнала. |
| `glm98k` | `--ngram FILE` · `--template FILE`<br>Укажите кэш n-грамм и шаблон чата. |

[62 переменные окружения по профилям](profiles/environment.ru.md) · [Настройки Nano](docs/mistral-nano.md#runtime-details) · [Ядра Swift](docs/swift-volta.md#switching-kernel-sets) · [DFlash2](research/validation/volta-dflash2.md#runtime-switches)

### Клиент и сервер

Параметр `--prefill-pace` доступен только в `llama-server`. Остальные флаги таблицы работают и в `llama-cli`.

| Флаг | Что делает | По умолчанию |
| --- | --- | --- |
| [`--abliterated`](docs/abliterated-lora.ru.md) или `--abliterated-lora GGUF` | Загружает адаптер из каталога первой части модели или по указанному пути. Применяется к основной модели Qwen4 или Nano с весом 1. | Выкл. |
| `--prefill-pace P` | Задаёт долю времени на обработку новых запросов во время генерации. В диапазоне 1–99 меньшие значения повышают приоритет текущих ответов. | 30%. `0` отключает регулирование, `100` снимает лимит. |
| `--fit-mmproj on\|off` или `-fit-mmproj` | Учитывает память проектора при автоматическом подборе параметров через `--fit`. При `off` задайте запас через `--fit-target`. | `on` |
| `--spec-draft-window N` | Ограничивает окно внимания черновика MTP последними N позициями. Значение `0` открывает весь контекст. | `32768` |
| `--spec-draft-ubatch N` | Задаёт размер микробатча черновика. Прежнее имя `--spec-draft-n-ubatch` тоже работает. | При `0` берётся `-ub` основной модели. |
| `--dump-expert-routing FILE` | При выгрузке модели сохраняет число обращений и запусков для каждого эксперта. | Выкл. |
| `--expert-profile FILE` | Использует эту статистику, чтобы в первую очередь разместить в видеопамяти часто используемых экспертов. | Равномерное размещение |
| `--dump-routing-trace FILE` | Записывает в двоичный файл, каких экспертов выбрал маршрутизатор для каждого токена. | Выкл. |
| `--dump-routing-trace-size N` | Задаёт размер буфера трассировки в МиБ на каждую видеокарту. N должно быть больше нуля. | `4` |

На нескольких GPU оба режима записи создают по файлу `FILE.devN` на карту. Для `--expert-profile` объедините **текстовые** файлы со счётчиками. Двоичная трассировка нужна для анализа.

### Расширенные флаги llama.cpp и конвертация GGUF

| Параметр | Как работает в ThunderLLM |
| --- | --- |
| `--mmproj-device CUDA0,CUDA1` | Принимает список устройств для проектора. Значение `none` оставляет проектор на CPU. |
| `--spec-type draft-eagle4` | Включает EAGLE4. Совместимый черновик укажите через `--spec-draft-model`. |
| `--override-tensor` | Принимает также дополнительные типы буферов, которые регистрирует бэкенд. |
| `--fit-target` | По умолчанию оставляет 1 024 МиБ на устройство, при тензорном разделении с параллельной обработкой экспертов — 800 МиБ. |
| `--port` | Порт сервера по умолчанию — `8080`. В исходной llama.cpp b12723 используется `9931`. |
| [`convert_hf_to_gguf.py`](convert_hf_to_gguf.py) `--mtp --mtp-shared-embd` | Совместимые черновики используют эмбеддинги токенов, выходную нормализацию и выходную проекцию основной модели. В метаданных GGUF отдельно задайте `<arch>.nextn_shared_target_tensors=true`. Для NemoChonk используйте `--mtp` без `--mtp-shared-embd`. |

При прямом запуске переменные `LLAMA_ARG_PREFILL_PACE`, `LLAMA_ARG_FIT_MMPROJ` и `LLAMA_ARG_SPEC_DRAFT_WINDOW` задают одноимённые параметры. Для микробатча черновика используйте `LLAMA_ARG_SPEC_DRAFT_UBATCH` вместо `LLAMA_ARG_SPEC_DRAFT_N_UBATCH`.

### Подготовка моделей, тесты и интеграции

| Инструмент | Флаги и настройки |
| --- | --- |
| [Подготовка Swift](profiles/swift_prepare.py) | `--model GGUF` читает модель. `--draft-ids FILE` создаёт файл ID, `--ru-template FILE` дополнительно сохраняет шаблон. Затем передайте эти файлы в `swift-512k`. |
| [Бенчмарк Qwen4](profiles/qwen4-bench.py) | `--server localhost:8080` указывает адрес. `--task count` или `--task prose` выбирает задание. `--depths 8192 131072 262144`, `--reps 3` и `--predict 160` задают длины входа, число повторов и длину ответа. |
| [Снимки контекста Qwen4](profiles/README.md#verification-on-sm70) | `--snapshot none` обрабатывает запрос целиком. Для `create` и `reuse` нужен сервер с `--slot-save-path`. `--tail 4096` задаёт длину суффикса. `--no-mtp` проверяет, что сервер не предлагал черновых токенов. |
| [Калибровка экспертов V100](scripts/v100-expert-profile.sh) | `--model`, `--file` и `--output` задают модель, корпус и текстовый профиль для `--expert-profile`. Дополнительно доступны `--ctx`, `--chunks` и `--bin-dir`. После `--` идут аргументы `llama-perplexity`. |
| [Статистика маршрутизации](tools/moe-route-stats/moe-route-stats.cpp) | `llama-moe-route-stats -m model.gguf -f prompt.txt -n 64 -o stats.bin` раздельно записывает статистику обработки запроса и генерации в двоичном формате MRS1. |
| [Загрузка Qwen3.8 и DFlash2](scripts/v100-get-models.sh) | `-s hf` или `-s modelscope` выбирает источник, `-d DIR` задаёт каталог моделей, `-q FILE` указывает путь к `llama-quantize`. |
| [Проверка двух GPU в Oboro VRAM](tools/oboro-vram/README.md#examples-and-benchmarks) | В примерах `split_linear.py` и `split_search.py` ключ `--run` запускает тест. `--route` выбирает маршрут, `--first-rows` задаёт разделение, `--warmup` и `--repeats` управляют прогревом и повторами. |
| [LibreChat](integrations/librechat/README.md) | `apply.py CHECKOUT` проверяет патч, `--apply` записывает изменения. В `tests/verify_reuse.py` ключи `--server` и `--model` задают сервер и модель, а `--openai-sdk` подключает проверку потока через SDK. |

### Стандартные флаги и настройки llama.cpp

ThunderLLM поддерживает стандартные параметры [llama.cpp **b12723**](https://github.com/ggml-org/llama.cpp/tree/b12723). Это базовая версия форка (`1.0.0-dev`, коммит [`abca6920`](https://github.com/ggml-org/llama.cpp/commit/abca6920035ed77c1d80eaf23d066e9d3a7c5b23) от 25 ноября 2026 года).

[Флаги CLI](https://github.com/ggml-org/llama.cpp/blob/b12723/tools/cli/README.md#usage) · [Флаги сервера](https://github.com/ggml-org/llama.cpp/blob/b12723/tools/server/README.md#usage) · [Настройки INI](https://github.com/ggml-org/llama.cpp/blob/b12723/docs/preset.md) · [Параметры сборки](https://github.com/ggml-org/llama.cpp/blob/b12723/docs/build.md)

Полные таблицы ThunderLLM доступны для [llama-cli](tools/cli/README.md#usage), [llama-server](tools/server/README.md#usage) и [llama-completion](tools/completion/README.md#usage). Справку для своей сборки можно получить через `--help`.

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

Для чата с запущенным сервером откройте второй терминал и выполните `build/bin/llama-cli --server-base http://127.0.0.1:8080`. Для запуска прямо из GGUF используйте `build/bin/llama-cli -m model.gguf`. Параметр `--color off` отключает цвет и оставляет текстовый заголовок.

Для сборки на CPU замените обе опции CUDA на `-DGGML_CUDA=OFF -DGGML_METAL=OFF`.

[Настройка LibreChat](integrations/librechat/README.md) · [Проверка сборки](research/validation/README.md) · [Устройство рантайма](docs/thunderllm-runtime.md) · [Измерения](research/README.md) · [Лицензии компонентов](licenses/README.md) · [llama.cpp-v100](docs/v100/README.en.md)

## Что нового

| [ThunderLLM v3.1.0](https://github.com/biscet/ThunderLLM/releases/tag/v3.1.0) | Изменения |
| --- | --- |
| [Abliterated LoRA](docs/abliterated-lora.ru.md) | Для Qwen4 35B A3B, Swift 4 и Mistral 5 Nano можно подключить локальную LoRA. Флаг `--abliterated` ищет её рядом с моделью, а `--abliterated-lora GGUF` принимает путь к файлу. |
| [Профили запуска](profiles/README.md) | Оба флага работают в шести профилях. По умолчанию адаптер выключен. |
| [История выпусков](WHATS_NEW.ru.md) | Конвертация, проверки, исправления для CPU и предыдущие версии. |
