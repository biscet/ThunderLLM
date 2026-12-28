# CUDA profile environment variables

**English** · [Русский](environment.ru.md) · [Launch flags](../README.md#cuda-profiles) · [Profiles](README.md)

The eight JSON profiles set 62 distinct variables. Tables show the values passed to the server. A dash means the profile leaves that variable unset. Settings computed from launch arguments are listed separately.

Run the [launcher](launch.py) with your input files and omit `--execute` to inspect `command` and `environment_overrides`. On execution it filters inherited `LLAMA_ARG_*` and `QWEN38_*` variables and, for Nano, `THUNDER_NEMO_*`. Profile settings take precedence. To vary one setting, run the command directly with the environment from the plan.

## Shared settings

Every profile sets `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The launcher derives `CUDA_VISIBLE_DEVICES` from `--devices` and resolves indices to verified UUIDs before starting the server. Each `--library-dir` adds a directory to the front of `LD_LIBRARY_PATH`.

## Qwen4, Swift and DFlash2

`THUNDER_QWEN4_RESIDENT=1` requires pinned host memory for the PLE table and CUDA placement for experts. The DFlash2 profile puts PLE on the second GPU and clears this variable. [Kernel settings](../research/validation/volta-dflash2.md#runtime-switches)

| Variable | [256K](qwen4-256k.json) | [512K Vision](qwen4-512k-vision.json) | [256K DFlash2](qwen4-256k-dflash2.json) | [Swift 512K](swift-512k.json) |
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

### Additional Swift settings

`--fast` changes `THUNDER_SWIFT_FAST` from `0` to `1`. The launcher passes the files specified by `--draft-ids` and `--mtp-gguf` through `THUNDER_SWIFT_DRAFT_IDS` and `THUNDER_SWIFT_MTP_GGUF`.

In Standard mode, [`--optimize-mtp`](../docs/swift-volta.md#how-optimized-mtp-works) with matching `--draft-ids` sets six variables to `1`. `THUNDER_SWIFT_LOOKUP15` · `THUNDER_SWIFT_COMPACT16` · `THUNDER_SWIFT_BANS17` · `THUNDER_SWIFT_BUDGET17` · `THUNDER_SWIFT_PEN17` · `THUNDER_SWIFT_SOFT18`

[Kernel selection](../docs/swift-volta.md#switching-kernel-sets) depends on `THUNDER_SWIFT_VOLTA_V2`, `THUNDER_SWIFT_VOLTA_V21` and `THUNDER_SWIFT_VOLTA_V22`.

## Qwen3.8 27B

`QWEN38_DFLASH_TAIL_PREFILL` limits draft prefill to the tail of eligible long, uncached text prompts. `QWEN38_DFLASH2_NO_RAW_COPY` skips a host copy of raw draft logits. [131K profile](README.md#qwen38-27b-q6_k-with-dflash2)

| Variable | [qwen131k](qwen131k.json) |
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

The [glm98k profile](glm98k.json) sets `GGML_SCHED_DEBUG=0`.

## Mistral 5 Nano

Both profiles check weights before sharing MTP tensors and gather selected KV rows. [Nano optimization details](../docs/mistral-nano.md#runtime-details)

| Variable | [Q3](mistral-nano-256k-q3.json) | [Q4](mistral-nano-256k-q4.json) |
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

## Additional modes

These settings are separate from the profile tables. Experimental Vision and Decision modes are off by default and can change responses.

| Component | Setting |
| --- | --- |
| [Qwen3VL on V100](../research/validation/volta-vision-decision.md#source-and-eligibility) | `GGML_CUDA_VOLTA_D72_FA=1` enables D72 for eligible single images. On V100, batches of up to four same-size images require mode `2`, `LLAMA_VISION_BATCH=1` and Flash Attention. |
| Projector | `LLAMA_VISION_BF16_PRECONVERT=1` converts eligible BF16 matrices to F16 after a numerical check. |
| [Decision](../research/validation/volta-vision-decision.md#decision-isolation) | `LLAMA_NONCAUSAL_PACK_EQUAL=1` permits batching independent, equal-length noncausal requests on supported models. |
| [LibreChat bridge](../integrations/librechat/README.md) | `THUNDER_BRIDGE_PORT` sets the listener port (1235). `THUNDER_SERVER_HOST` and `THUNDER_SERVER_PORT` select the upstream server (loopback and port 1234 by default). |
