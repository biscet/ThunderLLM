# Volta Vision and Decision

On 12 December 2026 we compared ThunderLLM `runtime` at `dcec4e4` with the [v100-optimized source](https://github.com/mistrjirka/llama.cpp/tree/9af35ec5abb6ebd23fe8356a2796411f59f440be). The combined build includes [QSA pool reuse](qwen4-qsa.md). QSA reuse is automatic for eligible sequences. The [Qwen4 vision profile](../../profiles/qwen4-512k-vision.json) keeps its F16 projector on the RTX 3060. The optional switches below stay off unless explicitly requested before loading the model.

## Source and eligibility

| Upstream change | What applies to this runtime |
| --- | --- |
| [263ec08](https://github.com/mistrjirka/llama.cpp/commit/263ec08e58b316fc5730c26f30d70eeba2756977) | The runtime already had native D3 and a causal Perplexity template. The converter now recognizes Perplexity v1.3 protocol 4 with noncausal full attention. The server verifies the protocol, unique separator and final marker, escapes payload markers and isolates noncausal questions. Legacy causal inputs keep their original template. |
| [ab514de](https://github.com/mistrjirka/llama.cpp/commit/ab514dee0c11078bdc673d0c6dd0cb6af8600b92) | The existing CUDA MMA implementation already has internal 80-wide tiles for D72. `GGML_CUDA_VOLTA_D72_FA=1` selects eligible single images on SM70. Mode `2` also permits up to four independent images. Only marked, aligned, unmasked Qwen3VL attention with F32 Q, F16 K/V, 16 heads, matching lengths of at least 128, no sinks or bias and no soft cap qualifies. FP32 accumulation builds keep their original dispatch. |
| [704c099](https://github.com/mistrjirka/llama.cpp/commit/704c099e2f0648e449690ddebfd30e1a9ded227c) | `LLAMA_VISION_BF16_PRECONVERT=1` checks each two-dimensional BF16 matrix on SM70 before loading as F16. All values and round trips must be finite, with squared error at most 1e-12 times the original squared norm. Rejected matrices stay BF16. Conversion uses bounded buffers and leaves the GGUF unchanged. |
| [b6186f8](https://github.com/mistrjirka/llama.cpp/commit/b6186f88bb33bd74aa466b3cefbc18bfcad59fd1) | `LLAMA_VISION_BATCH=1` permits up to four equal-size still images of at most 256 image tokens each on SM70 with D72 mode 2, or SM75. Flash attention must be enabled. Only shared matrix multiplies flatten the batch. Each image keeps its own attention and both temporal patch projections. Video and unequal shapes retain the existing path. SM75 was not tested here. |
| [55a3197](https://github.com/mistrjirka/llama.cpp/commit/55a31977e5d81989b50580b293ca7075ded4227a) | `LLAMA_NONCAUSAL_PACK_EQUAL=1` allows complete, independent Qwen35 D3 or Perplexity protocol 4 prompts of equal length in one microbatch. The hybrid decoder checks fresh contiguous sequence IDs, position order, one final output per sequence and no shared tokens, custom groups, state, embedding rows, rollback or samplers. A failed layout check retries the original splitter before computation. |
| [9af35ec](https://github.com/mistrjirka/llama.cpp/commit/9af35ec5abb6ebd23fe8356a2796411f59f440be) | The upstream automatic choices were evaluated individually. Output drift prevents enabling them in the default profile. The server always isolates noncausal context from prefix reuse. Causal chat stays on its existing scheduling and attention paths. |

Vision eligibility comes from the actual projector backend and metadata. The loader requires one device, Qwen3VL, width 1152, 16 query and KV heads, D72 and merge factor 2. Split devices, unavailable backend queries and unsupported architectures retain the original behavior. Explicit overrides cannot bypass shape or device restrictions.

The [earlier experimental branch](https://github.com/mistrjirka/llama.cpp/commit/f08f1ed7e194a644cfe22ce3dfac7092bbd14168) also explored external padding, graph-time casts and patch fusion. The native kernel and one-time conversion avoid those dependencies. This port excludes graph reuse experiments, joint Clef readouts, cross-request media scheduling and the legacy GGUF metadata rewriter. The latter assumes a particular file layout. Convert a source checkpoint with its matching `joint_config.json` for protocol 4.

## Qwen4 server comparison

The text model was Qwen4-35B-A3B UD-Q4_K_M on V100. We used the [256K profile](../../profiles/qwen4-256k.json) with 262,656 allocated positions, one slot, Q8_0 KV, MTP-3 and an explicit projector. This short image test used a smaller allocation than the 512K service so the projector could also run on V100. The F16 file is pinned in the 512K profile. The [BF16 file](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/mmproj-BF16.gguf) had SHA-256 `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e`.

Each process ran two warmups, then two passes over a text control, three single images (256, 512 and 1024 pixels square), four equal 256-pixel images and two unequal images. Each pass used greedy decoding and temperature 0.65 with seed 424242. Caching was disabled. The comparison covers all returned token IDs, message text and finish reason through the 56-token limit. A length stop establishes parity only through that limit. The small synthetic shapes test reproducibility, not general vision quality.

Values are medians for the 20 image requests per run. Prompt time includes media handling. Wall time includes generation, so a change in output length can affect it. GPU memory is peak server allocation sampled at 200 ms during inference. RSS is the process high-water mark. The last column counts image mismatches relative to the indicated row.

| Run | Projector | Prompt ms | Wall ms | Peak V100 / RTX MiB | RSS MiB | Length stops | Different outputs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | Original RTX F16 | 707.1 | 1116.6 | 27340 / 1156 | 13263 | 8 | Reference |
| B | Candidate RTX F16 | 744.5 | 1132.0 | 27340 / 1156 | 13017 | 8 | 0 vs A |
| T | V100 F16 TILE | 664.9 | 1026.1 | 28370 / 104 | 13029 | 6 | 12 vs B |
| M | V100 F16 D72 mode 2 | 685.3 | 1019.0 | 28366 / 104 | 13602 | 6 | 12 vs T |
| P | M with image batches | 629.2 | 1004.5 | 28366 / 104 | 13023 | 6 | 4 vs M |
| F | V100 BF16 TILE | 725.1 | 1082.5 | 28418 / 104 | 12940 | 6 | 14 vs T |
| C | F with F16 conversion | 644.8 | 1017.3 | 28374 / 104 | 12868 | 6 | 14 vs F |

Median prompt time in milliseconds by image input (four observations per cell)

| Run | 256 | 512 | 1024 | Four 256 | 256 + 512 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 389.1 | 551.4 | 1466.4 | 819.8 | 707.1 |
| B | 403.2 | 577.3 | 1504.5 | 829.6 | 744.5 |
| T | 396.9 | 508.4 | 1116.2 | 826.6 | 664.9 |
| M | 399.7 | 493.4 | 985.2 | 856.9 | 685.3 |
| P | 382.3 | 476.9 | 956.8 | 777.5 | 629.2 |
| F | 407.7 | 561.9 | 1341.4 | 891.9 | 725.1 |
| C | 384.5 | 492.2 | 1102.9 | 812.3 | 644.8 |

A and B matched on all 716 generated token IDs across 24 requests, including four text controls. All seven configurations returned the same text-only results. Repeats within each run agreed. The observed prompt and wall medians were slightly higher on B than on A. The arms ran consecutively in a fixed order with only two repeats, so the timings cannot establish a small performance difference. The [full-context QSA comparison](qwen4-qsa.md) used alternating pairs.

Moving the projector alone changed 12 of 20 image outputs. D72 reduced the 1024-pixel median but also changed 12 outputs relative to TILE. The first 256-pixel warmup on M took 28.75 seconds of prompt time, compared with 1.07 seconds on T. That cold-start outlier is excluded from both medians. Enabling encoder batches changed all four equal-size multi-image replies and left the unequal pair alone. Server logs confirmed one four-image batch per equal-size request, including the warmup.

C converted all 110 eligible matrices, with zero rejections. Its output token IDs matched T on all 24 requests, but differed from unconverted BF16 in 14 of 20 image requests. Keep BF16 conversion opt-in even where the speed gain is useful.

### Isolated encoder

With the F16 projector, the native MTMD API processed four distinct synthetic RGB gradients in order, first serially and then as a batch. Five timed passes followed one warmup. Median times cover all four images. NMSE is the sum of squared embedding differences divided by the squared norm of the serial reference.

| Input | V100 TILE serial ms | V100 D72 serial ms | V100 D72 batch ms | D72 batch vs D72 serial NMSE | RTX 3060 serial ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256 pixels, 64 tokens | 57.37 | 60.53 | 34.95 | 4.70e-5 | 85.45 |
| 512 pixels, 256 tokens | 196.66 | 158.03 | 142.47 | 3.77e-10 | 393.02 |

The fifth image and a pair of 400-token images were refused for batching. RTX 3060 also refused these experimental batches. Its serial embeddings were identical with D72 mode 2 and mode 0 at all three tested sizes. The corresponding V100 serial NMSEs were 1.18e-4, 2.32e-4 and 3.13e-4 for 256, 512 and 640 pixels.

### Replay

Start a dedicated server using the profile arguments with the desired projector device and `--no-warmup`. Set the switches before starting it. Run the [replay script](volta_vision.py) from the repository root. It uses only Python's standard library. The [observations](volta-vision.csv) contain SHA-256 digests of the compact JSON token arrays and content strings, encoded in UTF-8. Omit `--compare` to collect a fresh baseline.

```sh
python3 research/validation/volta_vision.py --port 8080 --run local \
    --compare research/validation/volta-vision.csv A > local.csv
```

## Decision isolation

The four-slot `/v1/systemone` test used 8192 context positions and a 1024-token microbatch, with separate and unified KV. It compared isolated questions, reordered and repeated groups, unequal lengths and concurrent calls. The reference is the isolated run with packing disabled. This endpoint returns labels and probabilities with zero generated tokens. We compared the full answers, including confidence. The table gives maximum absolute changes with packing explicitly enabled.

| Model | GPU | KV | Max probability delta | Max confidence delta |
| --- | --- | --- | ---: | ---: |
| Tiny D3 | V100 | Separate | 0 | 0 |
| Tiny D3 | V100 | Unified | 0.00010713 | 0.00000946 |
| Perplexity protocol fixture | V100 | Separate | 0.00012315 | 0.00024631 |
| Perplexity protocol fixture | V100 | Unified | 0.00012315 | 0.00024631 |
| D3 Nano Q8_0 | RTX 3060 | Separate | 0.00379224 | 0.00606871 |
| D3 Nano Q8_0 | RTX 3060 | Unified | 0.00330957 | 0.00650232 |

Default and explicitly disabled modes exactly reproduced the isolated answers in all six configurations. With packing enabled the choices agreed, but probabilities or confidence changed in five configurations. For [D3 Nano Q8_0](https://huggingface.co/ggml-org/vllm-d3-nano-GGUF/tree/f2256dfaff5b8337e8bf67ca064aeef18ee14a79) the four equal prompts had 92 tokens each. The server confirmed 368 tokens in one packed microbatch. The unequal pair ran separately. These were text-only requests.

The tiny [D3 checkpoint](https://huggingface.co/ggml-org-dev/tiny-d3-nano-for-testing-GGUF/tree/3b993335d662e8e0225afdf9222aa295000b012f) exercised the real D3 protocol. The Perplexity check used a protocol fixture with these same weights, v4 metadata and the v4 template. It verifies isolation and formatting only. Accuracy on a trained Perplexity model remains unmeasured. Unsupported protocol versions, a causal v4 configuration and a duplicate readout marker were rejected. A legacy causal template still worked, and unversioned noncausal requests remained isolated.

## Test coverage

- Seven CUDA `FLASH_ATTN_EXT` cases against CPU passed on V100 in both modes 0 and 2, and on RTX 3060 with mode 2 requested. Cases cover partial tiles, dense and permuted layouts and a four-image batch.
- CPU CTest passed `test-chat`, `test-server-component`, `test-kv-cache`, `test-kv-ring`, `test-mtmd-impl` and `test-mtmd-c-api`. Matrix checks include finite values, zeros, overflow, underflow, non-finite inputs, a chunk boundary and short reads.
- Seven profile checks, three converter tests and four targeted System One tests passed. The separate [QSA report](qwen4-qsa.md#known-baseline-test-failure) records a pre-existing rollback failure in `test-kpool-layout` on both builds.
