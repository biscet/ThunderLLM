# Mistral 5 Nano on Volta and Ampere

The text runtime recognizes `general.architecture = nemochonk`. See [the launch recipes](../profiles/README.md) for the two local GGUF sets. Pass the first part of the selected quantization. The second part is shared by the Q3 and Q4 exports. They are mixed precision. The Q4 export keeps the expert up projections and five down projections in MXFP4. The other expert down projections use IQ3_XXS.

The one-slot context holds 262,144 tokens in total, including the answer. Leave output space for the reasoning trace and final response. The optional draft is a separate one-layer MTP GGUF. The target verifies every proposal. Use the same tokenizer and model revision for both. The Swift 22-tensor override and compact draft vocabulary are specific to Swift.

## Upgrading from v2

ThunderLLM v3.0.0 changes the shared library major version of `libllama`, `libllama-common` and `libmtmd` to 3. Use a fresh build directory. Rebuild any native client linked to those libraries. HTTP clients can keep the same endpoint. The Nano profiles use the model alias `mistral-nano`. Existing Swift launch arguments and model files remain usable.

1. Build with CUDA 12 and native code for **both SM70 and SM86** using the [commands below](#reproducing-backend-checks). The Nano checks used CUDA 12.8.
2. In [the profile guide](../profiles/README.md#mistral-5-nano-95b-a7b-preview-at-256k), choose Q3 or Q4. Run without `--execute` to review the plan. Confirm the RTX is first and the V100 second. The launcher checks the exact shard and draft hashes in the [Q3](../profiles/mistral-nano-256k-q3.json) or [Q4](../profiles/mistral-nano-256k-q4.json) profile before executing.
3. Start one profile with `--execute`. Wait for `curl -fsS http://127.0.0.1:8080/health` to report `ok`. Test with a short chat request before filling the slot. The Q3 measurement left just 48 MiB free on the RTX.
4. To disable drafting, restart without `--draft-model` and `--draft-length`. To roll back to v2, stop the server and restore the previous executable, libraries, profile and supported model together. Nano requires v3.

If converting a Mistral-format checkpoint, use `--mistral-format --no-mtp` for the target and `--mistral-format --mtp` for the draft. Keep both embeddings and the output head in the draft. NemoChonk rejects `--mtp-shared-embd`. Runtime sharing follows a byte comparison. Locally converted files will have their own digests. The bundled profiles are pinned to specific exports.

## Runtime details

- Nano has 32 recurrent blocks and eight MQA blocks. Each recurrent token advances the delta rule through three Householder updates. Rollback replays the corresponding updates while the convolution history counts tokens.
- The attention indexer considers the full history and selects up to 2,048 positions per query. The original causal mask still applies. The MTP layer has its own attention and indexer cache.
- The CUDA backend handles three-stream projections with a small matrix kernel. It can fuse a BF16 or F16 3×3 residual mix, a 1×3 write and their sum. The graph must allow dropping both intermediate results without overlap. Set `THUNDER_DISABLE_MIX3=1` before startup to compare the unfused path.
- `THUNDER_NEMO_MTP_SHARE=1` allows a standalone draft to reuse matching embedding and output tensors. Each tensor must have the same type, strides, dimensions and backend buffer type as its target counterpart. The loader compares all bytes before reuse. Check for `sharing verified` in the log. A mismatch keeps separate storage.
- `THUNDER_NEMO_GATHER=1` is an experimental path for single-stream Q8_0 or F16 MQA with Flash Attention. When the available KV length reaches four times the selection width, gather the selected rows and corresponding mask entries per query before running attention. This changes accumulation order and uses temporary F16 buffers. Validate output and memory at the intended length.

### Q3 prefill

The Q3 recipe uses a logical batch of 24,576 tokens, a target microbatch of 384 and a draft microbatch of 64. During prompt ingestion the draft stores its K, V and indexer keys. With masked outputs and zero requested logits the rest of the draft layer can be skipped. Verification still uses the target model for every sampled token.

- `THUNDER_NEMO_MMQ_COMPACT=1` schedules expert tiles using the GPU's routing bounds. The kernel supports 768 × 4096 projections in both directions on SM70 and SM86 with Q8 activations and IQ3_XXS, IQ3_S or MXFP4 weights. Unmatched layouts and offloaded expert pointers keep the regular path. The Q3 profile uses 8 columns per tile. A 384-token microbatch reserves 992 candidate tiles per row group compared with 24,576 slots in the rectangular grid.
- `THUNDER_NEMO_GATHER_F16=1` together with `THUNDER_NEMO_GATHER=1` lets CUDA convert selected 256-component rows directly to half precision. The compact mask kernel reads the original mask in selection order. Each attention call uses at most 64 queries. The KV cache remains Q8_0.
- `THUNDER_NEMO_INPLACE_RS=1` lets a single occupied recurrent slot read its convolution and delta-rule states directly. Reset, pending replay inputs and multiple cells use the general gather. Q3 keeps a separate small scheduler for verification (`THUNDER_NEMO_SINGLE_SCHED=0`). Q4 retains a single scheduler.
- `THUNDER_NEMO_STREAM_LOAD=1` disables the eager prefault of all mapped model files when memory locking is off. This matters when the model exceeds physical RAM. `--no-warmup` allows verification of the output weight before CUDA repacks it.
- CUDA graph eligibility ignores the flattened hidden dimension of the three-stream projections. Ordinary projections still enforce the decode batch limit. `GGML_CUDA_VOLTA_GRAPH_REPLAY=1` reuses a validated graph on Volta.
- `THUNDER_NEMO_RANGE=1` passes one four-integer causal interval per query for ordered, contiguous single-slot CUDA Q8_0 caches at 8,192 positions or longer. The target, verification and draft indexers and selected-row gather agree on visibility. Mixed sequences, cache holes and unsupported layouts use the full mask.
- `THUNDER_NEMO_INDEX_TILE=3` stages up to 16,384 dequantized keys in 4 MiB of scratch for reuse by groups of 16 queries. Modes 2 and 3 use the same tensor-core products on F16-rounded keys and two half-precision parts of each query with F32 accumulation. Mode 2 dequantizes for each group. Mode 1 uses serial F32 reduction, which can change the ranking of nearly tied scores. Mode 0 restores the regular kernel. `THUNDER_NEMO_INDEX_TOPK=1` skips redundant radix passes on empty or singleton subsets.
- `THUNDER_NEMO_INDEX_CHUNK=1` limits temporary score matrices from 131,072 cached positions onward. The full input mask is shared by the tiles and all layers. Each tile reads its own mask rows and selects from all keys before the next tile runs. For a 384-token microbatch, each full score tile has 96 rows and each KV gather has 48.

### Q3 generation

The Q3 recipe proposes up to two draft tokens. The target evaluates the last sampled token and the proposals together. Every proposal still needs target approval. For a direct comparison to the previous one-proposal recipe, append `--draft-length 1`. Greedy output can vary with the verification batch size.

- `THUNDER_NEMO_MTP2=1` extends the two-row verification kernels to three rows. `GGML_CUDA_NANO_IQ3=6` specializes routed IQ3_XXS and IQ3_S matrix-vector products for ten of 512 experts and 768 × 4096 projections in either direction. For the up projection each warp splits into four groups of eight lanes. A group computes two rows by combining the three IQ3 blocks in the original reduction order. The down projection uses two rows per warp. Mode 5 keeps the previous up kernel with 24 active lanes per warp.
- `THUNDER_NEMO_GROUP=1` schedules the four independent GDP projections together. The Volta backend reuses one conversion of their common input. `THUNDER_NEMO_Q8=1` reduces only the active rows of compatible 16-warp Q8 projections while preserving the original summation order.
- `THUNDER_NEMO_PAD=1` packs Q, K and V into a single output and groups the three independent pads for query, decay and value. The layout keeps the decay on the first update and the query on the last update. A separate pair of projections feeds the GDN gating kernel.
- `THUNDER_NEMO_NORM=1` combines the three-stream residual read with RMS normalization and scaling. Each of 768 threads reads four triples through three aligned vector loads. The block reduces the same 24 nonempty warp sums as the original 1,024-thread kernel. It also fuses the strided final GDN read, SiLU gate, head normalization and scale. `THUNDER_NEMO_ACT=1` combines soft capping with squared ReLU. When the following Volta Q8 projection is eligible, these kernels emit an FP16 copy directly alongside the FP32 output.
- `THUNDER_NEMO_ACT_Q8=1` packs squared ReLU results into Q8_1 blocks in the activation kernel when a local IQ3 down projection is the only consumer. Each warp quantizes 32 elements using the same rounding and scale as the standalone packer. Shared activations, custom strides and distributed experts keep separate kernels.
- `THUNDER_NEMO_CONV=1` places the short replay convolution next to the window update. A single kernel reads all retained columns before overwriting the history, appends the QKV projections and applies the four-tap filter and SiLU. Only the single-slot graph with two or three tokens and a six-column history qualifies.
- `THUNDER_NEMO_GROUP_Q8=1` lets the four GDP projections share a Q8_1 conversion on SM86. Without the three-row specialization the products run in graph order. Views, repacked weights, overlapping outputs and other matrix shapes use the normal path.
- `THUNDER_NEMO_GATE_F32=1` specializes the 3072 × 512 F32 router projection on SM70. A single barrier separates the partial sums from their final reduction. `THUNDER_NEMO_ROUTER=1` assigns each expert a sigmoid lane and selects ten experts per row, choosing the lower ID on ties. `THUNDER_NEMO_REDUCE=1` splits a 768-column weighted sum into 24 warps per token with the original FP32 accumulation order.
- `THUNDER_NEMO_INDEX_FAST=1` uses aligned four-float reads for the decode radix histograms. The scalar path handles misaligned inputs and row widths that are not multiples of four.
- `THUNDER_NEMO_GATES=1` lets the 72-row and 24-row recurrent gates use one Q8_1 pack and one matrix-vector kernel. A value view separates the projections so the ordinary fallback still uses Q8 activations. Two and three verification rows retain the four-warp summation order.
- `THUNDER_NEMO_QKNORM=1` handles both sets of 128-component heads in a single launch. Each warp normalizes one head and applies its scale separately. Both views must use the same token stride, epsilon and factor.
- `THUNDER_NEMO_Q8_FIXED=1` specializes the SM70 packed Q8 kernel for one or three rows in the vocabulary and shared feed-forward projections. The K partition, tensor-core operations and accumulation order are unchanged.
- `THUNDER_NEMO_IQ3_LOAD=1` reads three aligned words for each eight IQ3_XXS grid indices in mode 6. The SM86 up projection reads its short Q8_1 activation from cache. SM70 retains shared staging for both directions.
- `THUNDER_NEMO_INDEX_STRIDE=1` stages pairs of consecutive Q8 keys in 17 aligned vector loads. Two groups of four lanes finish the same reduction tree for each pair. The existing decode path handles incomplete tiles.
- `THUNDER_NEMO_MV_GROUP=1` runs the four independent GDP projections in one SM86 launch for three verification rows. The kernel selects each weight and output pointer with constant indices to avoid a per-thread copy of the argument arrays.
- `THUNDER_NEMO_Q8_MULTI=1` specializes the matching four packed SM70 projections for K=3,072 and 576 tiles. Each segment retains its own scale stride and output buffer.
- `THUNDER_NEMO_ROUTER_LOOP=1` keeps the ten selections in a compact loop on SM70. The other GPU keeps the unrolled version.
- `THUNDER_NEMO_QK_PACK=1` combines Q/K normalization with sigmoid, decay and padding when the matching gate and three pads follow immediately. It requires both `THUNDER_NEMO_QKNORM` and `THUNDER_NEMO_PAD`.
- `THUNDER_NEMO_INDEX_GATHER=1` stages each selected 256-value Q8_0 row in 17 aligned vector loads and writes FP16 pairs. Other widths, counts outside 2,048, 4,096 and 6,144, and misaligned data use the generic gather.
- `THUNDER_NEMO_ROWS=1` gathers pending K, V and gate/beta state in a single launch. All three reads must share one row ID. A reset, overlapping buffers or an intervening operation keeps the individual gathers.
- `THUNDER_NEMO_GDN=2` fuses the state and four pending stores for compatible replay graphs. The short kernel processes 64 value columns and reads every third step. Mode 1 only fuses stores. If state, strides, sizes or graph dependencies are unsuitable, the backend falls back to the regular path.
- `THUNDER_NEMO_INDEX_DECODE=1` shares each Q8_0 key across the two or three verification rows from 8,192 positions onward. Eight lanes per key reproduce the original FP32 reduction tree. `THUNDER_NEMO_INDEX_PAIR=1` also handles single-query drafts. A block reads 64 consecutive 136-byte Q8_0 keys through aligned eight-byte loads. Each group of eight lanes reuses the query for two keys. Strided or unaligned layouts fall back to the original path. `THUNDER_NEMO_TOPK_DECODE=1` parallelizes the radix threshold selection for one to three rows and 2,048 selected keys. The selected set can appear in different orders.
- `THUNDER_NEMO_LOGITS=1` ranks the full 262,144-token vocabulary on SM70. `THUNDER_NEMO_MTP_TOP1=1` requests just the winning candidate for single-slot greedy backend drafting with no confidence threshold. At depth one, the draft need not return its hidden row. The second proposal still uses the first proposal's draft state.
- `THUNDER_NEMO_MTP_PREFIX=1` keeps the draft KV row computed for the last sampled token at depth one. `THUNDER_NEMO_MTP_PREFIX2=1` extends this to full two-proposal batches with partial draft rollback and two recurrent checkpoints. It discards the next unverified row before verification. Only accepted tokens are appended using verified target states. A pending pipeline write must reach the CUDA stream before the corresponding readiness event is recorded. `THUNDER_NEMO_MTP_HOST=1` forces the host-row comparison path for a direct server run.

The launcher sets a fixed environment. To isolate one change, run the command from the printed plan with its environment overrides, then toggle just that setting. For the rectangular expert kernel set `THUNDER_NEMO_MMQ_COMPACT=0`. Use `THUNDER_NEMO_MMQ_J=8` to hold column width fixed. Avoid increasing the target microbatch without checking memory during a real request.

### Measured Q3 context use

![Mistral 5 Nano Q3 on RTX 3060 and V100. For 8,192, 32,768 and 261,888 uncached input tokens the model generated 106.8, 110.0 and 98.6 tokens per second.](../media/mistral-nano-q3.png)

[Source data](benchmarks/mistral-nano-v3.csv) · [How to verify the rates](#checking-the-numbers) · [Q3 and Q4 launch profiles](../profiles/README.md#mistral-5-nano-95b-a7b-preview-at-256k)

These are development measurements for v3.0.0. The reference in the launcher comparison is an earlier Nano build. Version 2.3.0 has no Nano support. The final five switches are `THUNDER_NEMO_MV_GROUP`, `THUNDER_NEMO_Q8_MULTI`, `THUNDER_NEMO_ROUTER_LOOP`, `THUNDER_NEMO_QK_PACK` and `THUNDER_NEMO_INDEX_GATHER`. The same-binary comparison below isolates those switches.

The hardware was an RTX 3060 12 GiB and Tesla PG500-216 32 GiB with NVIDIA 580.196.11. The V100 power limit was set externally to 185 W for both builds. The launcher leaves GPU power settings unchanged. The model, IQ3_XXS weights, two draft tokens, Q8_0 KV and 262,144-token context were unchanged.

After warmup, three short prompts of 186, 109 and 211 tokens each ran twice with greedy sampling, seed 41 and a forced 128-token response. Together they averaged **104.24 tokens/s** compared with 102.41 on the reference build. The calculation divides 762 inter-token intervals by the total time spent generating the six responses. Prompt timing includes the first generated token. All 768 token IDs matched and both runs accepted 395 of 742 proposals. The corresponding direct server runs measured 101.26 and 104.64 tokens/s. Across the last 48 full intervals of a separate CUPTI trace, the mean kernel count per step went from 1390.7 to 1294.7 on identical output and draft counts.

A second check used the same binary for four rounds of six short requests with the five new options disabled, then four rounds with them enabled. Each round had a separate warmup. The aggregate rate went from 102.66 to 104.90 tokens/s (+2.19%). All 3,072 token IDs and draft counters matched, and 24 of 24 requests ran faster. The Russian radio prompt averaged 101.87 and 104.01 tokens/s across eight requests per setting. The two settings ran consecutively, so clock and temperature variation can affect these figures.

| Prompt tokens | Reused tokens | Prompt tokens/s | Generated tokens, old / new | Reference decode, tokens/s | Decode, tokens/s |
|---:|---:|---:|---:|---:|---:|
| 8,192 | 0 | 1,127.0 | 23 / 23 | 104.9 | 106.8 |
| 32,768 | 0 | 1,135.1 | 23 / 23 | 101.3 | 110.0 |
| 261,888 | 0 | 1,098.7 | 67 / 68 | 95.2 | 98.6 |
| 261,888 | 261,884 | — | 64 / 64 | 98.3 | 97.9 |

Each fresh archive contained a code one eighth of the way through. Both builds returned that code at all three lengths. In a separate direct comparison, three fresh 32,768-token inputs per build gave 1,124.8 and 1,124.6 prompt tokens/s and 112.00 and 110.97 decode tokens/s. These short completions totaled 69 tokens across three requests on the new build.

The longest fresh prompt took 238.4 seconds. The slowest of 11 log intervals averaged 1,026.8 prompt tokens/s. On this request the earlier build accepted 37 of 58 draft tokens. The new build accepted 37 of 60. The first ten output tokens and the final code matched on the longest prompt, but the intervening reasoning changed. Different draft acceptance rates and response lengths affect the comparison.

The last row shows the first forced 64-token continuation after prefix reuse. This limit cuts off the final code, so these repeats are used only for timing. Over three continuations, 189 inter-token intervals divided by the combined generation time gave 99.75 tokens/s, compared with 97.93 on the preceding build. A separate speed test forced up to 128 tokens for each of three follow-up questions twice after the same archive and first answer. These six inputs contained 261,985 to 261,994 tokens. Their aggregate decode rate was 89.93 tokens/s with individual results between 81.53 and 94.61. The prior run averaged 87.81 tokens/s on the same questions. The first answer is part of each new prompt, and 0 of the six follow-up inputs matched the prior run exactly.

Peak device memory was 11,861 and 31,768 MiB. The first card has little room for a display or another process. Peak V100 temperature was 74 °C. A prior 200 W tuning run reached the 78 °C benchmark cutoff. Check cooling before sustained use.

### Checking the numbers

The [timings](benchmarks/mistral-nano-v3.csv) cover 36 pairs. The `launcher`, `fresh` and `reuse` groups compare the earlier and final builds. The `switches` group compares the five switches off and on with the same executable. Each line records the number of fresh and cached input tokens and the length of the common output prefix. The reference columns come first. The first generated token belongs to prompt time.

Run `python3 docs/benchmarks/verify_nano.py` from the source root to recalculate the rates. The table contains counts and durations only. The script checks the reported arithmetic. Evaluating response quality or independently comparing outputs requires a separate run.

### Q4 coverage

The Q4 profile reserves the same 262,144-token slot with expert matrices from five blocks on the CPU. An early Q4 development build measured 48.34 tokens/s over six 128-token responses with three draft proposals per step. That run accepted 455 of 921 proposals. Its context was reserved but never filled. The Q4 and Q3 results come from different stages of development. These measurements cover text inference only.

### Reproducing backend checks

```bash
cmake -S . -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release \
  '-DCMAKE_CUDA_ARCHITECTURES=70-real;86-real' \
  '-DGGML_CUDA_FA_QUANTS=q8_0-q8_0;f16-f16' \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build --target llama-server test-backend-ops test-llama-archs -j 6
export CUDA_DEVICE_ORDER=PCI_BUS_ID
for gpu in CUDA0 CUDA1; do
  for op in MIX3 NEMO_KV NEMO_MASK; do
    build/bin/test-backend-ops test -b "$gpu" -o "$op"
  done
  build/bin/test-llama-archs -a nemochonk -b "$gpu"
done
(cd profiles && THUNDER_SERVER_HELP_BINARY=../build/bin/llama-server python3 -m unittest test_profiles)
```

The architecture test also rejects up to two draft tokens and compares the resulting logits against ordinary decoding. For the Q3 kernels run `tests/mistral-nano/check.sh build` on idle cards in the same order. Pass the two Q3 shards and the draft GGUF after the build directory to include the IQ3 comparison with real expert weights. The test compares the logits selection with a CPU ranking, checks one-, two- and three-row Q8 projections byte for byte on Volta, compares pending-state reads and fused IQ3 activation packing with their unfused equivalents and verifies dense and interval masks, tile offsets, scores and selected positions on both devices. The replay tests compare the changed history and convolution output byte for byte. Additional checks compare the router projection, selected experts, normalized weights, weighted reduction and grouped Q8 projections with each optimization disabled and enabled on the same GPU. The paired gate test preserves the separating view. The normalization test checks graph replays and fallback for mismatched shapes, layouts, epsilon and scale. The KV gather test covers all finite half scales paired with every signed byte and an odd row count. The combined pack test includes multiple view layouts and fallback cases.

Record prompt length, reused prefix, actual generated tokens, proposed and accepted draft counts, and decode time separately. A short prompt tests memory reservation only. To measure long-context generation, confirm the prompt and prefix counts in the response and verify a known record placed far from the query.

### Origins

The [NemoChonk implementation](https://github.com/ggml-org/llama.cpp/commit/80ca635e13fe0baadbb82861e5937b0400ce7ba2) and [MTP support](https://github.com/ggml-org/llama.cpp/commit/3ea58b123c87a5a9f414fd9cd7476092655e6b8f) come from llama.cpp. The graph and small matrix code also use [mistrjirka's v100-optimized branch](https://github.com/mistrjirka/llama.cpp/tree/ec09f57ccf30e111abaeaea7b7b5023483c6075a). These changes adapt them to ThunderLLM's existing Volta backend. See [component credits](../licenses/README.md).
