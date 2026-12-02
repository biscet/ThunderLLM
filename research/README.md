# ThunderLLM research

The [placement harness](harness/README.md) contains the original plan generator, GGUF reader, residency checks, synthetic workload and offline fixtures. It rejects occupied GPUs before loading the model.

The `measurements/` tables contain paired observations from the historical Qwen3.8-27B-UD-Q6_K experiments. They describe the original study binaries. They do not measure a new checkout of the combined runtime.

| Table | Comparison | Unit of observation |
| --- | --- | --- |
| `long-context-pairs.csv` | V100 versus V100 + RTX 3060, 3:1 layer split | One matched pair per input length, repeat and speculation mode. A is V100, B is split. |
| `reuse-pairs.csv` | Cold and warm prefix across placements | One pair per workload, repeat, prefix size and new input size |
| `slots-pairs.csv` | One versus two slots with intervening background work | One pair per workload and repeat, with actual cached-token counts |
| `dflash-pairs.csv` | DFlash2 off/on within each placement | One pair per workload, repeat and placement, draft on V100 |
| `cuda-graphs-pairs.csv` | CUDA Graphs off/on on V100 | One pair per workload and repeat |

The long-context study includes 128 output tokens per request. Wall time is measured client-side. Prefill and decode rates use the server's own counters. Energy sums both boards. Output equality compares the entire token sequence. Decode rates and equality should be evaluated together.

## Historical implementation variants

The [branch index](variants/branches.json) pins the nine research branches and lists their patch files. Copies under `variants/` preserve alternative attention reductions, skinny and mixed-quant kernels, cache paths, scheduler changes and integration experiments. Some target the same functions with incompatible approaches. Each file describes an individual experiment against its recorded source tree. Consult the corresponding branch before applying a variant. Host-specific build drivers and original author headers were removed from the exported patches.

The private `main` branch at `9f5856888011522eab48752bd72ea582cf818712` holds the original evidence manifests, Stage 2 and Stage 3 harnesses and studies, reports, per-request records, and release digests. The research branches retain the 131K coding and vision trials, GPU placement, KV reuse and Volta kernel experiments. Only the aggregate tables and reviewed reusable source accompany the runtime branch. Original traces, transcripts, device identifiers, training corpora and model files remain outside this tree.
