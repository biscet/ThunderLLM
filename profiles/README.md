# Native CUDA launch profiles

[Launch flags](../README.md#cuda-profiles) · [Environment variables](environment.md) · [Переменные окружения](environment.ru.md)

Run the commands below from this directory. They print JSON containing the exact argument vector and environment overrides. Supply local paths to the built CUDA server, models and sidecar files. Use the same main/auxiliary order when selecting devices. A GPU index or full UUID can be used for each selector.

All three Qwen4 profiles, `swift-512k` and both Nano profiles support [`--abliterated` and `--abliterated-lora GGUF`](../docs/abliterated-lora.md). These options require a rebuilt server with the corresponding flag.

## Mistral 5 Nano 95B A7B Preview at 256K

Set `MODELS` to the directory containing `GGUF`, `SERVER` to your v3 `llama-server` executable, and `RTX` and `V100` to the GPU indices shown by `nvidia-smi`. Select the **RTX 3060 12 GiB first, V100 32 GiB second**. Use a ThunderLLM build for SM86 and SM70. Both profiles have one 262,144-token slot shared by the prompt and answer, Q8_0 KV, Flash Attention, 10 CPU threads and a full attention window for the draft. Keep each GGUF pair together.

| Profile | RTX,V100 split | Batch / microbatch | MTP proposals | Expert blocks on CPU |
|---|---|---|---|---|
| `mistral-nano-256k-q3` | `13,28` | 24576 / 384 | 2 | None |
| `mistral-nano-256k-q4` | `10,31` | 256 / 64 | 3 | `18,19,20,23,25` |

```sh
Q3="$MODELS/GGUF/IQ3_XXS-VOLTA/Mistral-5-Nano-95B-A7B-Preview-IQ3_XXS-VOLTA-00001-of-00002.gguf"
Q4="$MODELS/GGUF/Q4-VOLTA/Mistral-5-Nano-95B-A7B-Preview-Q4-VOLTA-00001-of-00002.gguf"
MTP="$MODELS/GGUF/MTP/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"

python3 launch.py mistral-nano-256k-q3 --server "$SERVER" --devices "$RTX,$V100" \
  --model "$Q3" --draft-model "$MTP" --execute
python3 launch.py mistral-nano-256k-q4 --server "$SERVER" --devices "$RTX,$V100" \
  --model "$Q4" --draft-model "$MTP"
```

For a dry run, remove `--execute` from the first command. With that option the launcher verifies the two target shards and the MTP file by SHA-256, checks the GPUs and starts the Q3 server on loopback. The second prints the Q4 plan. Append `--execute` to launch it. Only Q3 has been tested with a 261,888-token prompt. See [measurements and memory limits](../docs/mistral-nano.md#measured-q3-context-use). Run one server at a time. Omit `--draft-model` for target-only operation. Adjust the proposal count with `--draft-length N`. Q3 runs the draft in microbatches of 64. Startup skips the model warmup so that identical output weights can be verified before in-place CUDA repacking. Warm up with a short request before timing.

Use `--tensor-split 11,30` to change the relative layer weights. The option `--cpu-experts 18,19` replaces the CPU block list and affects only routed up and down expert matrices. Use `--cpu-experts none` to clear the list. Recheck memory headroom after changing placement. See [runtime details](../docs/mistral-nano.md) for the selection and validation procedure.

Для обоих профилей укажите сначала RTX 3060, затем V100. Окно 262 144 токена включает запрос и ответ. Для замера без MTP передайте только первую часть модели в `--model`. Параметр `--draft-model` включает внешний MTP на V100. Список `--cpu-experts` задаёт номера блоков с матрицами экспертов на CPU. Без `--execute` команда только печатает план запуска.

## Swift-Qwen4 on Volta

For [Standard MTP](../docs/swift-volta.md#external-mtp), use `--mtp-gguf draft.gguf --draft-ids vocab.bin` to load a matching local draft. The independent `--optimize-mtp` option enables prefix lookup, compact top-1 and checked sampling. It also works with the built-in draft and prepared IDs. Both options require ThunderLLM v2.3.0 or later with matching libraries.

The default is v14 Standard. Add `--fast` for fitted Q8_0 projections. Answers and reasoning can change. [Comparison](../docs/benchmarks/swift-volta-v14.md)

For a local correction, use [`--fast --lora FILE.gguf`](../docs/swift-volta.md#fast-with-one-lora). The profile accepts one adapter at scale 1.0. Omit `--lora` for the baseline.

[Build and run the Swift profile](../docs/swift-volta.md) with a 32 GiB V100, an auxiliary RTX 3060, pinned PLE, MTP-3 and optional Russian guidance. The profile accepts locally prepared two-shard models. Use the checksum-pinned profiles below for their original Qwen4 artifacts.

## Qwen4 35B A3B UD-Q4_K_M on a 32 GiB V100

Use the two [Unsloth UD-Q4_K_M shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3ef64303abd0e81681d257437fc35d1ab0d49519/UD-Q4_K_M) in one directory. The first contains the model and the native MTP block. The second contains the IQ4_NL per-layer n-gram embedding table (PLE). Supply only the first filename. The launcher finds the sibling and verifies both SHA-256 hashes on execution. No separate draft file is needed.

```sh
MODEL="$MODELS/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
python3 launch.py qwen4-256k --server "$SERVER" --devices "$MAIN_GPU" --model "$MODEL"

systemd-run --user --scope -p MemorySwapMax=0 \
  python3 launch.py qwen4-256k --server "$SERVER" --devices "$MAIN_GPU" --model "$MODEL" --execute
```

The first command prints the plan. The second starts the server. Build ThunderLLM for CUDA 12.8 and SM70. The single slot has room for 262144 prompt tokens plus 512 more tokens. The target and draft use Q8_0 KV. A draft window of zero allows MTP to attend to the full context. The V100 holds the experts, token embeddings and KV. ThunderLLM's CUDA backend uses pinned host memory for the PLE table.

Execution requires an idle SM70 GPU with at least 31 GiB free, at least 11900 MiB available RAM, and a cgroup v2 scope with swap disabled. The profile sets `THUNDER_QWEN4_RESIDENT=1`. The loader rejects a pageable PLE buffer or an expert bank outside device memory. Look for `resident Qwen4: pinned host PLE` in the server log. The mapped buffer takes 10986.57 MiB. Disabling swap alone does not pin file-backed pages. The swap limit applies only to this scope.

### Запуск Qwen4 на V100

Положите обе части GGUF из указанной версии Unsloth рядом. Передайте путь только к первой части. В ней уже есть MTP, во второй хранится таблица n‑gram (PLE). Первая команда показывает план. Вторая проверяет SHA‑256 обеих частей и запускает сервер с запретом подкачки только для его группы процессов.

Нужна сборка ThunderLLM под CUDA 12.8 / SM70. Профиль рассчитан на один запрос длиной 262144 токена и ещё 512 токенов продолжения. MTP видит весь контекст. На V100 размещаются эксперты, эмбеддинги токенов и оба кеша KV. Кеши используют Q8_0, веса сохраняют исходное квантование. Перед запуском проверяются свободная видеопамять (от 31 ГиБ), доступная RAM (от 11900 МиБ) и лимит подкачки. Профиль включает `THUNDER_QWEN4_RESIDENT=1`. Загрузчик прервёт запуск, если таблица PLE не закреплена в RAM или эксперты оказались вне видеопамяти. Подтверждение в журнале — `resident Qwen4: pinned host PLE`. Размер таблицы 10 986,57 МиБ. Один запрет подкачки не защищает страницы файла от вытеснения.

### Verification on SM70

The profile uses batch and microbatch sizes of 2048. It enables `GGML_CUDA_ROUTER_GRID=1` for 1–4 token F32 router projections. Each of the 256 rows has its own CUDA block. The existing fused top-8 selection, expert dispatch and shared gate keep their graph positions. The 512K vision and 256K DFlash2 profiles also enable the router grid. No GGUF files are rewritten.

Use a CUDA 12.8 build with `CMAKE_CUDA_ARCHITECTURES=70`, `GGML_CUDA=ON` and `LLAMA_BUILD_TESTS=ON`. From the repository root with a single idle V100 visible and the CUDA libraries on the loader path, run

```sh
cmake --build build --target test-backend-ops-v100 test-volta-iq4-swiglu test-chat
build/bin/test-backend-ops-v100 test -b CUDA0 -o QSA_ATTN
build/bin/test-volta-iq4-swiglu
bash tests/test-volta-router-grid.sh build
build/bin/test-chat
```

With the profile running in a dedicated slot, use the following commands for full prompts. The client verifies the uncached token count, key retrieval, draft activity and reproducibility of generated IDs across repetitions. To measure only the last 4096 tokens on an already populated slot, configure a dedicated `--slot-save-path` on the server, then use `--snapshot create` followed by `--snapshot reuse`. Keep the model, KV format and draft configuration unchanged.

```sh
python3 profiles/qwen4-bench.py --server localhost:8080 --task count
python3 profiles/qwen4-bench.py --server localhost:8080 --task prose
```

The [source review](qwen4-source-review.json) pins the upstream revisions. The baseline already includes the fixes required to run the released GGUF with GPU experts, 8:1 QSA and native MTP. The parent revision could not complete this workload. The measurements below compare that working baseline with the selected profile. Prompt speeds cover all input tokens, including building the draft state, in one cold run per depth. Model loading and hash verification are excluded.

| Input tokens | Prompt t/s, baseline | Prompt t/s, selected | Counting t/s, baseline | Counting t/s, selected | V100 MiB, baseline / selected |
|---:|---:|---:|---:|---:|---:|
| 8192 | 1608 | 2142 | 133.9 | 129.1 | 26534 / 27418 |
| 131072 | 1607 | 2151 | 116.0 | 116.0 | 26534 / 27418 |
| 262144 | 1580 | 2078 | 111.3 | 106.1 | 26534 / 27418 |

At 262144 tokens, prompt processing fell from 165.90 s to 126.18 s. A follow-up prose request with a matching prefix decoded at 73.5 and 71.2 tokens/s respectively. The selected profile reached 83 °C on this card and the GPU clock dropped. Check cooling for sustained prefill.

For the isolated router test both variants used batches of 2048 and identical populated target and draft states. Three repetitions at each depth yielded matching greedy output hashes and acceptance counts. Median decode speed rose by 0.4–1.0% across counting and prose. This is a small gain. Changing batch size can change floating-point results, draft acceptance and free-form text. Synthetic recall and throughput do not establish general model quality.

The full LFUSE reordered graph operations and changed greedy prose even with its combined kernel disabled. Fused 256×8 selection and resident grouping showed no repeatable improvement over the existing backend. Extending Q8_INPLACE to the hyper-connection matrices slowed prompt processing. QFUSE was compared against the same MMVQ path with QPN8 disabled in both runs. QPN8 remained faster. Placing PLE on an RTX 3060 used a second GPU with little change in decode speed. The V100 alone cannot hold the complete PLE and the model even before allocating KV. These alternatives are excluded.

## Qwen4 256K with DFlash2 and GPU-resident PLE

This opt-in text profile uses a V100 32 GiB for inference and an RTX 3060 12 GiB for the per-layer embedding table. Select the V100 first. The launcher checks both UD-Q4_K_M shards and the [DFlash2 Q8_0 draft](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF/tree/90c21e219ee542ceaf02bb5e55adaf34688e7c56). It requires 31 GiB and 11,500 MiB of free VRAM respectively.

```sh
systemd-run --user --scope -p MemorySwapMax=0 \
  python3 launch.py qwen4-256k-dflash2 --server "$SERVER" --devices "$MAIN_GPU,$AUX_GPU" \
    --model "$MODEL" --draft "$DRAFT" --execute
```

Omit `--execute` to print the plan. Use a server built with CUDA support for SM70. The default combines three greedy proposals, Q8_0 KV and the fused top-8 down projection. In the [256K text trials](../research/validation/volta-dflash2.md), `--draft-length 2` gave higher median decode speed. It can change greedy continuations relative to native MTP with three proposals. Use temperature zero to reproduce the measurements. The generic `draft-dflash` argument detects DFlash2 from its selector. Verify 42/42 target and 6/6 draft layers on CUDA0, a 10,986.57 MiB CUDA1 model buffer, zero host weights and KV, and the `SM70 MoE fused top-8 down active` marker. The 512K vision profile uses a different memory layout.

Для текстового профиля 256K укажите сначала V100, затем RTX 3060. Таблица PLE занимает 10 986,57 МиБ на второй карте. Веса модели и черновика, оба кеша KV и эксперты остаются на видеокартах. Перед запуском проверяются SHA-256 обеих частей модели и черновика. Для повторения замеров укажите температуру 0. По умолчанию длина черновика равна трём. С `--draft-length 2` скорость выше, но продолжения могут отличаться.

## Qwen3.8 27B Q6_K with DFlash2

```sh
python3 launch.py qwen131k --server "$SERVER" --devices "$MAIN_GPU,$AUX_GPU" \
  --model "$MODELS/Qwen3.8-27B-UD-Q6_K.gguf" \
  --mmproj "$MODELS/mmproj-Qwen3.8-27B-Q8_0.gguf" \
  --draft "$MODELS/Qwen3.8-27B-DFlash2-Q4_K_M.gguf" \
  --log "$LOG_DIR/qwen-native.log"
```

This profile uses one 147456-token unified KV pool across two slots. Each slot can use up to 131072 tokens within that shared pool. The main GPU is a 32 GiB V100 (SM70). The auxiliary GPU is a 12 GiB RTX 3060 (SM86). Target layers run on the V100, with token embeddings and the vision projector on the RTX. The five-token DFlash2 draft uses the RTX and places its input projection and encoder output norm on the V100. Eight tuned runtime environment switches, F16 KV, direct I/O, the sampler, batch sizes and tensor placement are recorded in `qwen131k.json`. LibreChat's interactive and helper slots use the same persistent server.

## GLM 5.3 Flash Q5_K_M with n-gram speculation

```sh
python3 launch.py glm98k --server "$SERVER" --devices "$MAIN_GPU" \
  --model "$MODELS/GLM-5.3-Flash-35B-A18B-Q5_K_M.gguf" \
  --ngram "$MODELS/glm-q5-extra-1B.ngram" \
  --template "$MODELS/chat-direct-low.jinja"
```

The V100 holds one 98304-token slot with F16 KV, a two-token n-gram draft, the Extra 1B lookup cache, and the direct-answer template. The selected engine includes the GLM router normalization epsilon of 1e-20. The example uses its observed greedy decoding settings. The 34B training model has a different identity.

## Shared launch options

All profiles bind to loopback. Default ports are 8080 for Nano, Swift and Qwen4, 1234 for Qwen3.8 and 19653 for GLM. Use `--port` to change the listener and repeated `--library-dir` to prepend native and CUDA runtime library directories when the build requires them.

An operator can add `--execute` after reviewing the plan on an idle CUDA host. Execution checks any digests pinned in the profile, resolves the selected GPUs, checks compute capabilities and active CUDA clients, and runs the binary in the foreground. An occupied device aborts the launch. The launcher leaves service control to the operator. Supply a CUDA-enabled ThunderLLM build with the kernels and runtime options listed in the profile.

## Provenance and verification

The Qwen3.8 arguments come from `raw/selected-split/launch-check-only.json` in the November 27, 2026 speed-cache study. Environment switches and GPU ordering were cross-checked against its `profile/qwen-config.json`, `profile/trial.json`, and `profile/profile-receipt.json`. The December 1, 2026 GLM `epsilon-active-deployment.json` records the selected process arguments, context and live slot. The corresponding unit supplied PCI bus ordering and disabled scheduler debug. Paths, device identities and log destinations are local inputs. Distribution of the weight files, projector, draft, lookup cache and direct-answer template is separate.

```sh
PYTHONDONTWRITEBYTECODE=1 THUNDER_SERVER_HELP_BINARY="$SERVER" python3 -m unittest -v test_profiles
```

The tests render all plans using local fixtures, check simulated busy and mismatched devices, and compare every requested option with the supplied binary's help. They make no inference requests.
