# Swift-Qwen4 on Volta

The `swift-512k` profile runs a two-shard Swift-Qwen4-35B-A3B GGUF with MTP on a 32 GiB V100. A second GPU hosts the vision projector and, when possible, prompt checkpoints. The per-layer embedding table (PLE) stays in pinned host memory. The tested auxiliary device was an RTX 3060. The profile uses a single slot and binds to loopback.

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

## Data paths and compatibility

| Component | Behavior |
| --- | --- |
| CUDA | `THUNDER_SWIFT_VOLTA=1` selects the Swift optimizations. The launcher also enables graph replay, QSA, the MoE down projection and MTP reuse. Other launch profiles do not enable this preset. |
| Output matrix | For a compatible Swift-Qwen4 F16 head of 2,048 by 248,320 on CUDA, the loader converts chunks to Q8_0 in memory. The GGUF stays unchanged. Set `THUNDER_SWIFT_HEAD_Q8=0` to opt out. Keeping the original F16 matrix needs more VRAM. |
| Draft projection | `--draft-ids` sets `THUNDER_SWIFT_DRAFT_IDS`. Omit it for full-vocabulary proposals. The optional file contains sorted, unique little-endian 32-bit IDs. The tested set had 120,864 rows, adding about 252 MiB to the Q8_0 head. Only single-token top-1 draft proposals use it. Verification uses all 248,320 rows. A LoRA on the output matrix bypasses the compact projection. Changing the head type or proposal set can change output. |
| Four-position verification | The Volta path groups projections, fuses eligible hyper-connection operations, specializes the indexer and Q8_0 writes, and reduces repeated expert weight reads. The optimized router reduction explicitly preserves the first rounded product and subsequent fused multiply-add order. |
| Transfers | [Oboro VRAM](../tools/oboro-vram/README.md) pipelines eligible transfers through pinned memory when direct peer access is unavailable. Each GPU retains its own allocations. The bridge does not add hardware peer access or combine CUDA cores into one device. |
| Checkpoints | Requests with prompt reuse enabled store checkpoints in host memory. The separate RAM prompt cache stays disabled (`--cache-ram 0`). For requests with `cache_prompt` set to `false`, the server can keep up to two target checkpoint payloads on CUDA1, with staging on CUDA0. This needs one slot, two checkpoints, CUDA hooks and enough device memory. Set `THUNDER_SWIFT_SNAP5=0` to disable checkpoint transfers. Disabling VMM or peer copies at build time omits the bridge. |

## Switching kernel sets

Both templates use the same CUDA preset. The launcher enables `THUNDER_SWIFT_VOLTA=1` for `swift-512k`. Other profiles do not select it. Set `THUNDER_SWIFT_VOLTA_V2=0` in the server environment before launch to disable the new kernels and single-cell recurrent state views. This retains the older Volta settings, the selected template, the target output format, the draft vocabulary and the checkpoint policy. Start a new process after changing these variables.

The kernels specialize four-position verification on SM70. The router prepares the input to the local experts and schedules independent projections of the shared expert. Recurrent replay reads the previous state before committing the next one. Attention fuses four-row index pooling with normalization, key rotation with K/V writes, and the final rotation with output gating. The graph checks tensor shapes, layouts and consumers before skipping intermediate operations. Unsupported patterns follow the existing operators.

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

Build the shared CUDA backend and select an idle V100 with `CUDA_VISIBLE_DEVICES`. From the repository root, run the following commands.

```bash
bash tests/swift-volta/v2/compare.sh build/bin build/bin
bash tests/swift-volta/check.sh build
```

The first command runs both kernel selections against the same library. You may instead pass two ABI-compatible directories containing the reference and candidate CUDA libraries. It compiles 23 small graphs with generated inputs, compares 301,612,368 bytes of output per selection, and checks the activation messages. A separate router case disables the grid optimization to check the fallback. The second command runs six earlier comparisons with the v2 paths disabled.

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
