# Qwen4 QSA pool inputs on V100

The compact single-sequence path copies the unchanged slot and member indices into the current graph and builds the remaining pools from the first dirty or newly marked entry. Pool ends live with the sequence layout. A rollback trims the prefix at the same boundary as the slots. Visibility, tails, padding, scores and top-k are evaluated for each batch.

## Measurement

The A/B server used the original `set_input_kpool` body from `runtime` at `dcec4e4455f1df9af5ff0ad5be09f34a05dc31bf` and the candidate body in the same process, with common layout bookkeeping. The [Qwen4 256K profile](../../profiles/qwen4-256k.json) ran on a single V100 with UD-Q4_K_M, Q8_0 KV for both contexts, native MTP-3 and one slot. Both GGUF shards matched the profile digests. Expert weights and KV were on the GPU. PLE occupied 10,986.57 MiB of pinned host memory.

A synthetic weather log ended with a request for a prose explanation. Each run restored the same target and draft snapshot, evaluated 1,024 new prompt tokens to reach the given depth, then generated 320 tokens with greedy sampling and seed 123. Rates use server timings and exclude snapshot I/O. Prefill covers the 1,024-token suffix. Separate warmups and profiling requests were excluded. Each series alternated AB and BA for ten pairs. The 8K repeat followed both long runs.

Medians are shown as A / B. The last two columns give the median and median absolute deviation of the per-pair relative change in generation speed. These use individual matched trials, so they can differ from the ratio of separate medians.

| Context | Decode tok/s | ms/token | Prefill tok/s | Peak RSS MiB | Peak VRAM MiB | Accepted drafts % | Paired change | MAD (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8K | 84.563 / 84.440 | 11.826 / 11.843 | 1592.8 / 1595.2 | 12021 / 12021 | 27442 / 27442 | 39.05 / 39.00 | +0.006% | 0.064 |
| 128K | 82.615 / 83.134 | 12.104 / 12.029 | 1520.3 / 1526.3 | 12231 / 12231 | 27442 / 27442 | 44.28 / 44.28 | +0.643% | 0.080 |
| 256K | 71.130 / 71.947 | 14.059 / 13.899 | 1479.8 / 1474.4 | 12351 / 12351 | 27442 / 27442 | 38.03 / 38.03 | +1.169% | 0.102 |
| 8K repeat | 84.168 / 84.165 | 11.881 / 11.881 | 1568.7 / 1570.6 | 12277 / 12277 | 27442 / 27442 | 39.00 / 39.00 | +0.030% | 0.079 |

Memory was sampled every 200 ms during each request. Draft acceptance is the ratio of total accepted tokens to total proposed tokens per arm. See the [paired observations](qwen4-qsa-pairs.csv) for rates, draft counts and hashes of the verified token lists.

## Host preparation and device transfer

Medians in microseconds per call, A / B. CPU time covers the host input builder. CUDA events measured the entire upload runs containing pool cells and member indices, including any adjacent inputs packed by the scheduler. The probes ran separately from throughput measurement.

| Context | CPU draft (1 token) | H2D draft | CPU verify (4 tokens) | H2D verify |
| --- | ---: | ---: | ---: | ---: |
| 8K | 8.5 / 3.1 | 44.4 / 44.5 | 12.8 / 5.4 | 74.1 / 73.5 |
| 128K | 109.8 / 27.8 | 327.2 / 325.7 | 158.6 / 49.8 | 355.6 / 355.4 |
| 256K | 244.2 / 51.2 | 594.6 / 595.3 | 314.4 / 94.6 | 638.6 / 639.9 |

At 128K and 256K the candidate won all ten pairs per depth. The middle eight ordered paired changes ranged from +0.485% to +0.781% at 128K and +0.787% to +1.291% at 256K. Both AB and BA orders showed a gain. The host cache reduces preparation work while every graph still receives a complete copy of the metadata. The 256K prefill suffix was about 0.36% slower by separate medians.

## Output checks

For each of 32 chat cases (four prompt types, two sampling modes, four lengths) and 18 additional continuations, the baseline ran twice before a checked candidate pass. Each triplet agreed on token IDs and stop conditions. Chat comparisons also matched the text and all function names and argument strings. Random transport IDs were excluded. The tests used greedy decoding and sampling at temperature 0.65 with seed 424242.

All eight explicit tool requests called `lookup_station` with station 73. Both paths also produced unsolicited tool calls in six distractor cases. One chat case and three continuations reached the output cap. Equal outputs establish parity on these prompts, including shared model errors.

For 5,043 server batches, the measurement build filled inputs with the original code, saved the bytes, poisoned the buffers, ran the candidate and compared every tensor and the pool end positions. It reused a prefix in 4,937 batches. The one-layer draft context and the ten-layer target context each used their own layout.

Across all 20 short pairs the median change was +0.016% with an order-statistic interval of -0.063% to +0.071% (sixth and fifteenth sorted changes). No consistent short-context regression was observed. All 80 measured generations matched token for token within each depth. One 8K baseline run accepted 173 of 438 proposals instead of 172 of 441. The same count appeared in the candidate warmup before the repeat.

### Known baseline test failure

With graph reuse disabled, `test-kpool-layout` returned a failure on both the unmodified library and the checked build. The `single` test compared speculative rollback with a different batch schedule (straight decode). Both reported NMSE 0.00296333 at position 152, over the existing 0.0001 threshold. This exits the case before its refused-cut and refill checks. The threshold is unchanged. The other six groups passed on both libraries, including the 2,048-cell boundary. The new single-slot checkpoint and full-restore comparisons both reported zero NMSE. All 299 instrumented input comparisons in the native run passed, including 95 fallback calls.

## Running the layout checks

The model-dependent executable is built with `LLAMA_BUILD_TESTS=ON`. On an idle V100 with the same model and memory placement, use the following command. Remove `LLAMA_GRAPH_REUSE_DISABLE` to allow graph reuse.

```sh
cmake --build build --target test-kpool-layout
LLAMA_GRAPH_REUSE_DISABLE=1 THUNDER_QWEN4_RESIDENT=1 GGML_CUDA_ROUTER_GRID=1 \
    build/bin/test-kpool-layout -m "$MODEL" --device CUDA0 --split-mode none -ngl all \
    --fit off -c 4096 -b 512 -ub 256 -t 4 -ctk q8_0 -ctv q8_0 -fa on \
    --load-mode dio --lazy-mode on -ot '^token_embd[.]weight$=CUDA0'
```

The test exercises speculative rollback, pool size transitions, shared and independent sequences, slot reuse and checkpoint restore. The single-sequence restore case checks logits against a separate context after clearing and reusing the slot. The additional byte comparison and CUDA event probes used for this study run only in the measurement build.
