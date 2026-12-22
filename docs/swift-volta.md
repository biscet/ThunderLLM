# Swift-Qwen4 on Volta

The `swift-512k` profile runs a two-shard Swift-Qwen4-35B-A3B GGUF with MTP on a 32 GiB V100. A second GPU hosts the vision projector and, when possible, prompt checkpoints. The per-layer embedding table (PLE) stays in pinned host memory. The tested auxiliary device was an RTX 3060. The profile uses a single slot and binds to loopback.

## Upgrading to v2.3.0

Rebuild the server and its shared libraries from the same tag. Keep the two original model shards and the vision projector. The Standard and Fast commands below still work. Both new options are **launcher** arguments for `profiles/launch.py swift-512k`. An older server can ignore their environment settings.

| Standard mode | Arguments after the model and projector |
| --- | --- |
| Built-in draft with prepared IDs | `--draft-ids swift-ids.bin` |
| Built-in draft with optimized verification | `--draft-ids swift-ids.bin --optimize-mtp` |
| Separate draft with its own vocabulary | `--mtp-gguf draft.gguf --draft-ids vocab.bin` |
| Separate draft with optimized verification | `--mtp-gguf draft.gguf --draft-ids vocab.bin --optimize-mtp` |

### External MTP

The supported input is a single GGUF v3 with 22 dense tensors for the Qwen4Exp NextN block and a file of 120,864 strictly increasing little-endian int32 token IDs starting at zero. Use a pair trained for your exact Standard base. The profile checks the header and the ID range. Verify the supplier's checksums before starting. The server checks names, shapes, storage types and offsets against both splits and uses direct I/O. It takes the tokenizer, routed experts, router and indexer from the base. The on-disk files stay unchanged.

Set the variables described under [Build and prepare](#build-and-prepare) and point `DRAFT` and `IDS` at a matching local pair. A separate draft is optional. This release contains no draft weights.

```bash
python3 profiles/launch.py swift-512k --server build/bin/llama-server \
  --devices "$MAIN_GPU,$AUX_GPU" --model "$MODEL" --mmproj "$MMPROJ" \
  --mtp-gguf "$DRAFT" --draft-ids "$IDS" --optimize-mtp
```

Check the plan for `THUNDER_SWIFT_FAST=0`, `THUNDER_SWIFT_MTP_GGUF` and `THUNDER_SWIFT_DRAFT_IDS`. Start inside the swap-limited scope shown under [Run](#run) with `--execute`. Inspect the startup log for `loaded 22 external Swift MTP tensors` and `Swift MTP draft rows 120864`. Remove `--optimize-mtp` to disable the new runtime paths. To return to the original draft, also remove `--mtp-gguf` and restore the IDs from `swift_prepare.py`. Restart after each change. Keep Fast and correction LoRAs separate.

### How optimized MTP works

| Switch set by the launcher | Work reduced |
| --- | --- |
| `THUNDER_SWIFT_LOOKUP15` | On a matching suffix of 24–64 tokens, offer the next three IDs from the current prefix. Search up to 8,192 positions. Target verification still checks each proposal. |
| `THUNDER_SWIFT_COMPACT16` | Reduce 120,864 draft scores to one index on SM70 and map it to the full vocabulary ID. |
| `THUNDER_SWIFT_BANS17` | Retain enough candidates to cover hard token bans before top-k sampling. |
| `THUNDER_SWIFT_BUDGET17` | Simulate reachable reasoning-budget states on a copy. Use reduced rows only while the budget passes scores through. |
| `THUNDER_SWIFT_PEN17`, `THUNDER_SWIFT_SOFT18` | Apply an eligible penalty or finite bias to a copy of the best 64 scores. Check the cutoff against a bound on discarded scores before sampling. |

The server keeps the original sampling chain and random generator. Uncertain cutoffs, ties and unsupported sampler combinations use full logits. The flags target single-slot Standard with MTP-3. [Paired results and limits](benchmarks/swift-volta-v23.md) cover a tuned draft together with the runtime changes.

## Upgrading to v2.2.1

The `swift-512k` launcher accepts one local LoRA with `--fast`. If you have the v2.2.0 server and its matching libraries, update `profiles/launch.py` in that checkout. Its JSON profiles are unchanged. Existing commands without `--lora` work as before. On older builds, rebuild the server and libraries together.

### Upgrading to v2.2.0

Rebuild the server and its shared libraries together. The `swift-512k` launcher selects v14 Standard. Existing model shards, projector, MTP IDs and optional Russian template still work. Add `--fast` to opt in to lower-precision projections. On the [archived comparison](benchmarks/swift-volta-v14.md), Standard reproduced all 79 older answers. Fast changed 52 of them.

### Upgrading to v2.1.0

Rebuild `llama-server` and use the shared libraries from that build. Updating only the profile leaves the old CUDA code in place. The Swift templates, draft IDs and KV cache settings from v2.0.1 remain compatible. The [benchmark report](benchmarks/swift-volta-v13.md) compares the v11–v13 kernel sets.

For [Qwen4-35B-A3B-Q4-VOLTA](https://huggingface.co/biscet/Qwen4-35B-A3B-Q4-VOLTA), keep both language shards and the BF16 projector. Remove any `--override-kv` that was added to make the name contain `Swift-Qwen4`. The loader accepts the exact Q4-VOLTA name alongside the upstream naming pattern. It still checks the architecture, tensor layout, dimensions, data type and CUDA buffer. The API alias is independent of the GGUF name.

## Build and prepare

Use Linux with cgroup v2 and a CUDA toolkit that supports SM70. The validation build used CUDA 12, a Release configuration, and Q8_0 and F16 attention kernels. Reconfigure older build directories with `-DLLAMA_BUILD_IS_DEV=OFF` for the release version string.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DGGML_CUDA_GRAPHS=ON \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_IS_DEV=OFF \
  '-DGGML_CUDA_FA_QUANTS=q8_0-q8_0;f16-f16'
cmake --build build --parallel 2 --target llama-server
```

Set `MODEL` to the first shard ending in `-00001-of-00002.gguf` and keep the second shard next to it. Set `MMPROJ` to the compatible vision projector. Set `MAIN_GPU` and `AUX_GPU` to distinct NVIDIA indices or UUIDs, in that order. The launcher checks the two files, device capabilities, available memory and swap limits before execution. Use your own trusted weights. The profile does not pin a particular merge or download models.

The following optional preparation step generates the compact MTP vocabulary and a language guidance template from the first shard. Use a fresh directory for the output files. The generator refuses to overwrite existing files.

```bash
python3 -m pip install -e ./gguf-py
python3 profiles/swift_prepare.py --model "$MODEL" \
  --draft-ids swift-ids.bin --ru-template swift-ru.jinja
```

## Run

For Standard, use the command below. For Fast, add `--fast`. The dry run prints `THUNDER_SWIFT_FAST=0` or `1` under `environment_overrides`. Keep `--draft-ids` when using the original Q4-VOLTA files.

```bash
python3 profiles/launch.py swift-512k --server build/bin/llama-server \
  --devices "$MAIN_GPU,$AUX_GPU" --model "$MODEL" --mmproj "$MMPROJ" \
  --draft-ids swift-ids.bin
```

The command prints the launch plan locally. To start the server, run the same command with `--execute` inside a cgroup with swap disabled. For example, the following command also selects the optional Russian guidance template.

```bash
systemd-run --user --scope -p MemorySwapMax=0 \
  python3 profiles/launch.py swift-512k --server build/bin/llama-server \
  --devices "$MAIN_GPU,$AUX_GPU" --model "$MODEL" --mmproj "$MMPROJ" \
  --draft-ids swift-ids.bin --ru-template swift-ru.jinja --execute
```

The model alias is `oboro-swift`. The default port is 8080. Use `--port` to change it. The original template uses temperature 1.0. With `--ru-template` the default becomes 0.5. The generated template inserts guidance only when there is a user message and no explicit system or developer message. Pass `swift_guidance=false` in the chat template arguments to suppress the insertion.

The profile sets the context to 524,800 tokens, uses Q8_0 for both KV caches, and allows three MTP proposals per step. No separate generation or reasoning limit is set. The context and available memory still bound each request.

Both templates reuse matching prompt prefixes by default. The first request after a restart starts with an empty slot. An unrelated request can replace the prefix. A follow-up may need to replay a few tokens after the last checkpoint. To check reuse, read `usage.prompt_tokens_details.cached_tokens` in the chat completion response. For streaming requests set `stream_options.include_usage` to `true`. For a cold benchmark, pass `"cache_prompt": false` on each request.

## Fast with one LoRA

Use a correction designed for your exact Fast weights. The profile forwards one GGUF to `llama-server` at scale 1.0. The runtime flag `--fast` selects the quantization and kernel path. A LoRA applies an additional weight update. Keep corrections for Fast off Standard and avoid reapplying language fixes already merged into the model.

Supply your local paths from the preparation step. This example uses the original shards and a separate MTP vocabulary. Omit `--draft-ids` when using a compatible GGUF with embedded draft IDs.

```bash
export LORA=/path/to/fast-correction.gguf
python3 profiles/launch.py swift-512k --fast --lora "$LORA" \
  --server build/bin/llama-server --devices "$MAIN_GPU,$AUX_GPU" \
  --model "$MODEL" --mmproj "$MMPROJ" --draft-ids swift-ids.bin
```

Check the printed plan for `THUNDER_SWIFT_FAST=1` and a single `--lora` path. To start, use the same command with the swap limit and `--execute`.

```bash
systemd-run --user --scope -p MemorySwapMax=0 \
  python3 profiles/launch.py swift-512k --fast --lora "$LORA" \
  --server build/bin/llama-server --devices "$MAIN_GPU,$AUX_GPU" \
  --model "$MODEL" --mmproj "$MMPROJ" --draft-ids swift-ids.bin --execute
```

The launcher checks the path and basic GGUF header, rejects LFS pointers and prevents stacking. Use a path without commas, quotes or line breaks. The server validates adapter metadata, tensor names and dimensions at load time. Check the source and checksum yourself to confirm the intended base weights. A successful dry run cannot establish model compatibility.

The usual GPU, host memory and swap checks apply. Allow extra memory for adapter tensors. LoRA operations can reduce throughput. The [v14 benchmarks](benchmarks/swift-volta-v14.md) cover runs without correction adapters. To compare, stop the process, remove `--lora "$LORA"` and restart with the same model, template, seed and sampling settings. Remove `--fast` too for Standard on the original F16 projections.

## Data paths and compatibility

| Component | Behavior |
| --- | --- |
| CUDA | `THUNDER_SWIFT_VOLTA=1` selects the Swift optimizations. The launcher also enables graph replay, QSA, the MoE down projection and MTP reuse. Other launch profiles do not enable this preset. |
| Output matrix | For a compatible Swift-Qwen4 F16 head of 2,048 by 248,320 on CUDA, the loader converts chunks to Q8_0 in memory. The GGUF stays unchanged. Set `THUNDER_SWIFT_HEAD_Q8=0` to opt out. Keeping the original F16 matrix needs more VRAM. |
| Draft projection | `--draft-ids` sets `THUNDER_SWIFT_DRAFT_IDS`. An explicit file takes precedence. Without a file, v14 reads `thunderllm.swift.draft_ids` if present on an eligible GGUF. Otherwise it uses the full vocabulary. The optional file contains sorted, unique little-endian 32-bit IDs. The tested set had 120,864 rows, adding about 252 MiB to the Q8_0 head. Only single-token top-1 draft proposals use it. Verification uses all 248,320 rows. A LoRA on the output matrix bypasses the compact projection. Changing the head type or proposal set can change output. |
| Four-position verification | The Volta path groups projections, fuses eligible hyper-connection operations, specializes the indexer and Q8_0 writes, and reduces repeated expert weight reads. The optimized router reduction explicitly preserves the first rounded product and subsequent fused multiply-add order. |
| Transfers | [Oboro VRAM](../tools/oboro-vram/README.md) pipelines eligible transfers through pinned memory when direct peer access is unavailable. Each GPU retains its own allocations. The bridge does not add hardware peer access or combine CUDA cores into one device. |
| Checkpoints | Requests with prompt reuse enabled store checkpoints in host memory. The separate RAM prompt cache stays disabled (`--cache-ram 0`). For requests with `cache_prompt` set to `false`, the server can keep up to two target checkpoint payloads on CUDA1, with staging on CUDA0. This needs one slot, two checkpoints, CUDA hooks and enough device memory. Set `THUNDER_SWIFT_SNAP5=0` to disable checkpoint transfers. Disabling VMM or peer copies at build time omits the bridge. |

## Switching kernel sets

Both templates use `THUNDER_SWIFT_VOLTA=1`. Set the following variables before starting the process. Restart after changing them. These settings preserve the chat template and prefix cache policy. Pass the original draft ID file when comparing older kernels.

| Setting | Kernel selection |
| --- | --- |
| `swift-512k` defaults | v14 Standard with v13 projection precision |
| `swift-512k --fast` | v14 Fast with fitted Q8_0 projections and fused input and output kernels |
| `THUNDER_SWIFT_VOLTA_V22=0` | v2.1 kernels, including v12 and v13. Disables the Fast conversion and embedded draft IDs |
| `THUNDER_SWIFT_VOLTA_V21=0` | v2.0, including v11 and single-cell recurrent state views |
| `THUNDER_SWIFT_VOLTA_V2=0` | Original v1.1 Volta paths, overriding all newer selections |

The SM70 kernels combine Q/K/V preparation, sparse attention reduction, rotation and gating. The expert path pairs local and shared projections and reuses weight blocks across token positions. These paths check the graph, tensor layouts, memory ranges and consumers before skipping intermediate operations. Unsupported cases use the previous dispatch.

For MTP, the backend can unpack the codes and scales of five Q5_K draft projections into extra GPU storage. It limits this storage to 64 MiB per buffer, leaves at least 320 MiB free at allocation time and falls back when space is tight. The GGUF remains unchanged. Set `THUNDER_SWIFT_PACK13=0` to disable the extra copies.

On ELF builds with the CUDA hook available, the graph can group up to 16 small metadata writes for batches of at most four tokens. It flushes pending writes before overlapping or incompatible operations and synchronizes before leaving the input loop. The single-sequence MTP context reuses one KV metadata slot after the scheduler wait. Pipeline-parallel contexts keep their existing buffers.

## How v14 works

Standard skips score tiles outside the visible range during sparse attention prefill, specializes grouped Q6_K expert down projections and uses a compact QSA kernel. During eligible single-slot MTP-3 decoding the draft can reuse three tokens after a matching ten-token suffix in the last 8,192 positions. The compact draft can rank blocks using the top two bits of Q8 codes, then reconstruct selected Q8 rows for scoring. The verifier retains the entire target vocabulary. A different draft can change output even with fixed sampling settings.

Fast adds conversion of 130 F16 matrices across backbone layers 0–39 when the shape, CUDA buffer and model match. A Q8_0 block starts with the GGML reference codes. Up to two rounds fit the scale and round the codes again. A round is kept only when it reduces squared error. The output head keeps its existing Q8_0 conversion. The MTP layer, experts and projector are excluded from this fitting step.

The loader accepts already converted Q8_0 tensors without requantizing them. Switching to Standard cannot recover F16 weights from a Q8_0 file. To compare profiles at the original precision, use the same original F16-containing GGUF for both runs. A compatible `qwen4exp` file can declare `thunderllm.swift.profile` as `v14-fast` and supply `thunderllm.swift.draft_ids` as 120,864 strictly increasing INT32 IDs, starting with zero. These IDs are used only for eligible compact MTP proposals.

| Measurement | v13 | Standard | Fast |
| --- | ---: | ---: | ---: |
| Decode with Russian guidance, tok/s | 231.54 | 247.02 | 268.58 |
| Original template, tok/s | 227.66 | 239.79 | 269.84 |
| Cold prefill at 56,524 tokens, tok/s | 1,946.97 | 2,667.01 | 2,651.27 |
| Graded responses | 53/54 | 53/54 | 54/54 |

[Archived V100 results and limitations](benchmarks/swift-volta-v14.md) · [Per-request data](benchmarks/swift-volta-v14.json)

## v2.1.0 measurements

| Template | v11 decode | v12 decode | v13 decode | Change vs v11 | v13 with prompt and HTTP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Russian guidance | 206.53 | 220.68 | **233.64** | +13.12% | 201.88 tok/s |
| Original | 201.90 | 217.56 | **227.66** | +12.76% | 203.83 tok/s |

The rates are in tokens per second. These development runs used the same merged Swift tensors, V100 and RTX 3060, temperature zero, 384 output tokens per task and no prompt reuse. The v11 column is a fresh baseline. The 18,432 v13 token IDs matched v11. On a 56,389-token input, decode reached 213.04 tokens/s with the original template. Prompt processing took 29.54 of 31.36 seconds. The tests did not fill the configured context window.

See [the measurement protocol](benchmarks/swift-volta-v13.md) and [per-task data](benchmarks/swift-volta-v13.json) for natural stopping, MTP acceptance, cache reuse, memory use and limitations.

## v2.0.0 measurements

These measurements compare two stages of the Swift optimizations, v10 and v11. They use the same Swift-Qwen4-35B-A3B Q4_K_M weights, 32 GiB V100, RTX 3060, Q8_0 output head and 120,864-row draft vocabulary. The v11 kernels are the basis of the v2.0.0 preset. The v10 column refers to a development baseline.

| Chat template | v10 decode, tokens/s | v11 decode, tokens/s | v11 individual runs | v11 including prompt processing and local HTTP, tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Original | 190.12 | **200.92** | 201.04, 200.80 | 181.93 |
| Russian guidance | 194.91 | **206.27** | 205.94, 206.61 | 180.93 |

Each warmed run used 12 English and Russian tasks with 384 generated tokens per task, temperature zero, seed 41 and no prompt reuse. Each template had one baseline run and two candidate runs. Decode rate divides the number of tokens after the first token of each response by total decode time. End-to-end rate includes all generated tokens and the full local request time. The 18,432 generated token IDs and the MTP proposal and acceptance counts in the candidate runs matched the corresponding baseline runs.

With natural stopping, the original template averaged 209.69 tokens/s on 64 requests at temperature 1.0. Russian guidance averaged 179.22 tokens/s on two runs of 14 different requests at temperature 0.5. The two sets cover different tasks. A separate retrieval request brought the total to 79 distinct cases. All final answers, reasoning hashes, lengths and stop reasons matched the development baseline. Both stages passed 20 of 20 factual checks and 33 of 34 Python tasks. Both failed MBPP 277. These checks cover only the tested inputs and seeds.

On two longer inputs with the original template, v11 reached 217.49 tokens/s at 19,599 prompt tokens and 193.59 tokens/s at 56,389. Each length was measured once. The configured 524,800-token window was not filled. These numbers measure text generation and exclude vision processing.

## Reproducing the CUDA checks

For v14, the first two commands below run on the host. The last command requires a shared Linux CUDA build and one idle V100. It compares Q8 projection outputs, QSA selections and grouped Q6_K outputs. The draft comparison reconstructs all rows with diagnostic mode 9. Normal mode 4 deliberately prunes candidates and needs a separate answer-level comparison.

```bash
c++ -std=c++17 -Iggml/include tests/swift-volta/v22/host.cpp -Lbuild/bin -Wl,-rpath,"$PWD/build/bin" -lggml-base -o build/swift-v14-host
build/swift-v14-host
CUDA_VISIBLE_DEVICES=0 bash tests/swift-volta/v22/compare.sh build/bin
```

The model name and preset checks also run on a POSIX host without a GPU.

```bash
c++ -std=c++17 tests/swift-volta/v21/settings.cpp -o build/swift-settings
build/swift-settings
```

Build the shared CUDA backend and select an idle V100 with `CUDA_VISIBLE_DEVICES`. From the repository root, run the following commands.

```bash
bash tests/swift-volta/v21/compare.sh build/bin build/bin
bash tests/swift-volta/v2/compare.sh build/bin build/bin
bash tests/swift-volta/check.sh build
```

The first command compares the v2.0 and v2.1 selections across 49 generated cases, checks 779,663,384 bytes of output per selection and tests the shared expert fallback. Use Linux with a shared CUDA build and allow at least 256 MiB of temporary disk space. You can also give the script separate v2.0 and v2.1 library directories, in that order. The metadata slot in the MTP context needs a separate server test.

The second command checks the earlier v10 and v11 paths on 23 graphs, including a separate router fallback. The final command runs six legacy comparisons with v2 paths disabled.

Run `python3 profiles/test_profiles.py` and `python3 profiles/test_swift_prepare.py` to test the launcher and the preparation tool. Install the local GGUF reader and set `THUNDER_SERVER_HELP_BINARY` to your server executable to include all checks.

## Earlier measurements

The figures below compare two local optimization stages of Swift on the same weights and hardware. Both already used the Q8_0 output head and the same draft vocabulary. These figures do not measure a general speedup over ThunderLLM v1.0.0 or a quality change from the original F16 head.

| Generation after the first token | Swift v6 | Swift v7 | Change |
| --- | ---: | ---: | ---: |
| 12 short prompts, three runs per stage | 151.88 tok/s | 156.30 tok/s | +2.9% |
| 19,599 input tokens, two runs per stage | 167.71 tok/s | 175.72 tok/s | +4.8% |
| 56,389 input tokens, two runs per stage | 149.79 tok/s | 155.45 tok/s | +3.8% |

Each timed request used temperature zero, seed 41, no prompt reuse and 384 output tokens. Rates use total decode time after the first token. The longest request took 31.61 s in v6 and 31.56 s in v7 including prompt processing. The configured window was not filled to 512K.

The separate answer check compared 78 final texts without forcing an output length. All matched across v6 and v7. The scored subset passed 20 of 20 factual checks and 33 of 34 Python tasks. Both versions failed MBPP 277. Text agreement alone does not establish factual or grammatical correctness.

The integrated v1.1.0 profile reproduced all 4,608 token IDs and MTP counts in a fresh 12-prompt run at 156.02 tok/s. The two longer requests reached 174.49 and 155.28 tok/s respectively, with matching token IDs and MTP counts. All six prompt-reuse requests, all 78 final answers, and a separate retrieval check matched v7. The Russian profile reached the test service’s 13 GiB memory limit without swapping or an out-of-memory kill. Leave enough host memory for other workloads. Model files, generated sidecars, chat transcripts and machine logs are excluded from this release.
