# Qwen4 MTP-3 decode on V100

Measured against ThunderLLM `runtime` at `2a2ce56830583a03cfc9ac0ce96de41cccec98d5` with the [512K vision profile](../../profiles/qwen4-512k-vision.json). Both text shards and the F16 projector matched the profile's SHA-256 digests. The profile uses one slot of 524,800 tokens, a 2,048-token microbatch, MTP depth 3, Q8_0 K and V in both contexts, and flash attention. The text model was Qwen4-35B-A3B UD-Q4_K_M. All 42 layers, the experts and both KV caches ran on the 32 GiB V100. PLE used 10,986.57 MiB of pinned host memory. The RTX 3060 ran the vision projector.

## Changes

- For supported Qwen4 CUDA MTP requests, the device returns 64 scores and IDs for each verification row plus a finite-value check. For a requested top-k from 1 through 63, the host requires strict order through the cutoff and a normal cutoff value. A tie affecting the retained set, a non-finite value or an ambiguous cutoff triggers a full-row transfer for the entire batch before sampling. The original sampler chain still performs filtering, the random draw and acceptance.
- The check requires a single sequence, no model split, a deterministic draft and a compatible sampler chain. Requests with active penalties, grammar, token biases, probability output or incompatible replay modes keep their existing paths. For small Qwen4 CUDA top-k batches on one device the host can wait for both copies together without recording a separate output event. Greedy verification still uses the same candidate scores and tie order. The target sampler is cloned only for verification that may need checkpoint rollback.
- With at most four input tokens and all pools guaranteed to fit, QSA reuses the visible IDs in pool order, including tail and padding, across layers. The raw and pooled key updates still execute. A single sequence with disjoint pools can mark new representatives by pool.
- For longer CUDA contexts, a checked prefix of contiguous pool slots and member indices is reconstructed on device. The host retains complete cached indices for fallback. The graph receives the remaining suffix with padding. Rollback shortens the verified prefix, and graph reuse checks its length. The floating-point range is bounded to exact integer values.

## Isolating the changes

A separate instrumented server toggled one change per request, reversing order on alternating prompts. For five prompts with 256 sampled output tokens each the median paired change was +27.51% for checked GPU top-k alone, +0.77% for deferring the sampler copy, +0.51% for marking new pools by index and +1.44% for reusing all visible indices. For six greedy prompts, waiting for the small output copies together improved the median pair by 17.94% on top of the other changes. These effects overlap. The trials matched the generated tokens even when the number of proposed drafts varied. These exploratory trials are excluded from the main table.

## Protocol

The server ran on an isolated loopback port with `--no-warmup` and an empty directory for synthetic slot files. Each build received explicit warmup requests. The baseline and patch ran in separate processes on the same host. Both were built in Release mode with GCC 13.3, CUDA 12.8, SM70 and CUDA graphs. The CUDA device code sections matched byte for byte. Timed runs used the source changes in this patch without diagnostic switches.

Six short prompts cover English, Russian, Python and TypeScript. Four additional inputs of 1,900, 2,047, 2,050 and 4,096 tokens probe the transition around the 2,048-token selection budget. Long prompts contain deterministic synthetic weather observations and three embedded codes. For each depth, the baseline evaluated a prefix from scratch and saved a slot. Each trial restored the corresponding prefix and processed the last 1,024 tokens to reach the listed prompt length. Tests used greedy decoding and sampling at temperature 0.65, top-k 20, top-p 0.9, min-p 0.05, repeat penalty 1.0 and fixed seeds. At each depth the three greedy trials repeat one continuation. The sampled trials vary the seed.

### Results

Rates are medians of the server's generation counter in tokens per second. They exclude loading, snapshot I/O, prefill and warmups. The paired change is the median of the individual ratios minus one. MAD is its median absolute deviation in percentage points. The [observations](qwen4-decode-pairs.csv) also record client request times, prompt times, generated lengths, proposal counts, response digests and GPU samples. Short groups and run order limit the precision of small differences.

| Prompt tokens | Temperature | Pairs | Base tok/s | Patch tok/s | Paired change | MAD (pp) | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Short | 0 | 6 | 89.00 | 106.34 | +19.69% | 0.29 | 6 |
| Short | 0.65 | 6 | 82.20 | 106.60 | +29.89% | 0.20 | 6 |
| 1,900–4,096 | 0 | 4 | 87.88 | 103.39 | +17.32% | 0.07 | 4 |
| 1,900–4,096 | 0.65 | 4 | 83.07 | 106.31 | +27.49% | 0.26 | 4 |
| 8,192 | 0 | 3 | 79.52 | 92.95 | +16.90% | 0.07 | 3 |
| 8,192 | 0.65 | 3 | 77.70 | 98.28 | +26.56% | 0.08 | 3 |
| 131,072 | 0 | 3 | 79.68 | 96.72 | +21.71% | 0.31 | 3 |
| 131,072 | 0.65 | 3 | 68.05 | 89.62 | +31.91% | 0.23 | 3 |
| 262,144 | 0 | 3 | 69.89 | 89.28 | +27.43% | 0.26 | 3 |
| 262,144 | 0.65 | 3 | 66.98 | 92.06 | +37.62% | 0.18 | 3 |
| 524,288 | 0 | 3 | 64.57 | 89.26 | +38.23% | 0.09 | 3 |
| 524,288 | 0.65 | 3 | 59.30 | 87.73 | +46.92% | 0.94 | 3 |

The two versions agreed on 77 responses and 11,912 generated token IDs. Baseline accepted 6,393 of 16,449 draft tokens (38.87%). Patch accepted 6,393 of 16,449 draft tokens (38.87%). Per-request proposal and acceptance counts also agreed.

Peak sampled V100 usage during measured requests was 30,534 MiB in the baseline and 30,552 MiB with the patch. The projector GPU peaked at 1,041 and 1,041 MiB respectively. Clock samples for the longer generations are included in the CSV. The first control pass and a fresh baseline server returned the same 5,664 token IDs across 49 short, boundary, chat, guard and vision cases. The median paired differences between control runs for short prompts were −0.22% at zero temperature and −0.30% at 0.65.

### Output checks

The model made the same four formatting errors across both versions. It enclosed a correct JSON array in Markdown fences at both temperatures and answered with a sentence when asked for only the temperature after a tool call. Eight of twelve chat task checks passed, or 16 of 20 including vision and recall. Both function calls used station 73. Both reasoning prompts returned 4271. The four vision answers identified red before blue. Each of the four recall checks retrieved the three codes in order.

The chat checks compare generated token IDs, trimmed message text, finish and stop reasons, reasoning content and tool names and argument strings. Randomly assigned request and call IDs are excluded. Completion checks include the token sequence, response text, stop type, stopping word and returned probability data. The guards exercise top-k 0, 1, 2, 40, 63, 64 and 80, penalties, logit bias, probability output and grammar. The image fixtures contain one or two synthetic red and blue images. These tests establish equivalence for this set of requests. They do not measure general task accuracy or cover other models, GPUs or concurrent slots.

### Native checks

The full macOS CPU build passed 36 selected CTest cases. The scheduler selection test skipped because its required hardware was unavailable. All seven launch profile checks passed with the compiled server. The two patches were also applied to separate clean trees. The sampling patch passed five targeted CPU tests. The QSA patch passed six.

On Ubuntu the candidate passed the sampling, chat, server component, KV cache and QSA input tests. The CUDA run of `test-qsa-inputs --cuda` matched all selected IDs and reconstructed indices. The sampler test covers 500 seeded comparisons with clear rankings, cutoff ties and internal ties. It checks retained probabilities and the next RNG draw. Dedicated guards cover signed zero, subnormal thresholds, unsorted candidates and non-finite rows.

### Independent prefill

A second 512K run on the patched server built a new snapshot from an empty slot. The baseline and patched versions processed 523,264 input tokens in 292.95 and 292.54 seconds respectively. Each time is a single observation. Background compilation and weight verification overlapped part of the baseline prefill. The difference does not establish a prefill speedup. With the new snapshot all seven answers matched the reference, including 1,562 generated tokens and the three retrieved codes. Median decode was 90.32 tok/s at T=0 and 87.69 at T=0.65. This extra run is excluded from the paired table.

The two independently built snapshots of 523,264 input tokens were 6,704,944,220 bytes each. A full file comparison found 1,102 different bytes, confined to the first K row, the first V row and the first pooled index row of the draft model. All target data matched. As a control, the unmodified server ingested the same 7,168-token prefix twice, each time following different preceding text. The same three draft rows differed (1,147 bytes). This is consistent with the first draft token using the hidden state saved from the previous batch. The control demonstrates that the difference can occur on the baseline. This study makes no claim of byte-identical independent slot files.

### Streaming chat

An extra test used the OpenAI streaming chat endpoint with fixed seeds, thinking disabled and the server's default filters. Four English and Russian prompts per temperature requested 192 tokens. Two follow-ups tested prompt reuse. All ten streams matched on assembled text, reasoning text, finish reason, token counts, prompt length and cached length. The streaming API exposes text deltas, so this check is separate from the 77 token-level comparisons. The follow-ups ended naturally and reused 234 and 38 tokens respectively in both builds.

| Temperature | Decode tok/s, base → patch | First visible text, ms | End of stream, ms |
| --- | ---: | ---: | ---: |
| 0 | 84.85 → 101.58 | 303.80 → 271.00 | 2,655.62 → 2,228.39 |
| 0.65 | 81.00 → 105.53 | 318.26 → 285.56 | 2,696.38 → 2,106.61 |

These medians cover the four length-limited prompts per temperature. The two shorter follow-ups are excluded. The patched server ran after the long test and the baseline used a fresh process. Warm state differs, so the latency results are descriptive. To repeat, run `python3 research/probes/qwen4_stream.py --save base-stream.jsonl` on the baseline, switch servers and use `--save patch-stream.jsonl`. Then use `--compare base-stream.jsonl patch-stream.jsonl`.

### Known baseline failure

With graph reuse disabled, the separate model-dependent `test-kpool-layout` returned a failure in both builds. At position 152 the single-sequence speculative rollback run and a straight decode with a different batch schedule differed by NMSE 0.00296333. Both builds exceeded the existing 0.0001 threshold by the same amount. The threshold is unchanged. The other six groups passed on both versions. Six explicit logit checks around save, restore and sequence copies each reported zero NMSE. This result limits the equivalence claim to matched schedules and tested requests.

```sh
cmake --build build --target test-kpool-layout
LLAMA_GRAPH_REUSE_DISABLE=1 THUNDER_QWEN4_RESIDENT=1 GGML_CUDA_ROUTER_GRID=1 \
    build/bin/test-kpool-layout -m "$MODEL" --device CUDA0 --split-mode none -ngl all \
    --fit off -c 4096 -b 512 -ub 256 -t 4 -ctk q8_0 -ctv q8_0 -fa on \
    --load-mode dio --lazy-mode on -ot '^token_embd[.]weight$=CUDA0'
```

## Reproduction

Run on an idle test instance. The probe replaces the contents of slot 0. Set `MODEL` and `MMPROJ` to the GGUF paths. Use the same software and device order for both versions. For example, build each checkout with the following options.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DGGML_CUDA_GRAPHS=ON \
  -DGGML_CUDA_FA_QUANTS='q8_0-q8_0;f16-f16' -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=ON
cmake --build build --target llama-server test-chat test-sampling test-server-component test-kv-cache
# The new input test is available on the patched checkout.
cmake --build build --target test-qsa-inputs
ctest --test-dir build -R '^(test-chat|test-sampling|test-server-component|test-kv-cache|test-qsa-inputs)$' --output-on-failure
build/bin/test-qsa-inputs --cuda
```

With the V100 exposed as CUDA0 and the RTX 3060 as CUDA1, start each server using the profile's arguments and environment. Set the loopback port to 19847. Add `--slot-save-path "$SLOTS" --no-warmup`. Use the same directory for both servers. Keep about 13 GiB of disk space free for the four snapshots.

The following launch example expects exported paths in `MODEL`, `MMPROJ` and `SLOTS`. Select the GPUs in `CUDA_VISIBLE_DEVICES` first. Use a fresh, writable slot directory for the baseline.

```sh
python3 - <<'PY'
import json
import os
from pathlib import Path

profile = json.loads(Path("profiles/qwen4-512k-vision.json").read_text())
params = dict(model=os.environ["MODEL"], mmproj=os.environ["MMPROJ"], port=19847)
command = ["build/bin/llama-server", *(s.format(**params) for s in profile["arguments"])]
command += ["--slot-save-path", os.environ["SLOTS"], "--no-warmup"]
os.execve(command[0], command, {**os.environ, **profile["environment"]})
PY
```

Run the scripts from the patched checkout with Python 3.10 or later in another terminal once the server is ready.

```sh
run=research/probes/qwen4_decode.py
# Baseline
python3 "$run" base warm short quality guards images crossing --reps 6
python3 "$run" base_long 8192 131072 262144 524288 --reps 3

# Switch to the patched build and repeat.
python3 "$run" patch warm short quality guards images crossing --reps 6
python3 "$run" patch_long 8192 131072 262144 524288 --reps 3 --reuse
python3 research/probes/compare_qwen4_decode.py \
    --base results/base.jsonl results/base_long.jsonl \
    --patch results/patch.jsonl results/patch_long.jsonl \
    --expect 77 --csv observations.csv
```

The comparator exits on duplicate or missing cases, prompt or cache length mismatches, and differences in token IDs, response digests or grades. Sampled GPU memory, clocks and temperatures in the published CSV were joined separately from `nvidia-smi` at 500 ms intervals using the request start and end times. Blank telemetry means no sample fell within a short request. For an independent prefill, remove `--reuse` and pass a fresh `--prefix` when running the patched long suite.
