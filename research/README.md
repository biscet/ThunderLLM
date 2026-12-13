# ThunderLLM research

[Study reports in English](https://github.com/biscet/LM-Docs/blob/main/docs/runtime/thunderllm.md) · [Отчёт на русском](https://github.com/biscet/LM-Docs/blob/main/docs/runtime/thunderllm.ru.md)

- [OboroLabs](https://github.com/OboroAI/OboroLabs/tree/main/examples/thunderllm) publishes the study measurements, exclusions and comparison tools. Its [placement harness](https://github.com/OboroAI/OboroLabs/tree/main/tools/thunderllm) also measures bandwidth and analyzes Stage 2 and 3 runs offline.
- [Model Improvement Lab](https://github.com/biscet/Model-Improvement-Lab#evaluate-a-draft) compares token sequences, draft acceptance and latency.
- [Native probes](probes/README.md) check logits, recurrent state, long-context attention and top-1 selection.
- [Runtime checks](validation/README.md) cover the local build and client integrations.
- [Qwen4 MTP-3 decode](validation/qwen4-decode.md) compares checked GPU sampling and QSA input preparation through 512K with token-level replay.
- [DFlash2 and Volta](validation/volta-dflash2.md) covers the 256K text profile, optional CUDA paths and a separate FP8 experiment.
- [Qwen4 QSA pool reuse](validation/qwen4-qsa.md) compares host preparation, GPU transfers and paired generation rates at 8K, 128K and 256K.
- [Volta Vision and Decision](validation/volta-vision-decision.md) compares Qwen4 output tokens, image latency, memory and independent Decision results on CUDA.

## Paired measurements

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

The [study index](variants/studies.json) maps nine studies to 37 experimental patch files. Two cache studies changed no source. Overlapping patches are alternative implementations and may require different base trees. Installation paths in the configuration examples are illustrative. The build does not apply these patches.

The [runtime source guide](../docs/thunderllm-runtime.md) identifies the integrated implementations, upstream revisions and two additional platform patches. To verify the files here, run `shasum -a 256 -c research/SHA256SUMS` from the repository root.
