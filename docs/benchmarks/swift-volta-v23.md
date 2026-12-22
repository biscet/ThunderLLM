# Swift Standard RU on Volta

The optimized configuration decoded **64,545 generated tokens in 288.26 seconds**, down from 299.51 seconds on the same 48 Russian prompts. It was faster on 46 prompts. The paired gain was **3.90%**, with a 95% bootstrap interval of **3.34–4.48%** across prompts.

These are archived V100 measurements from the development builds that informed v2.3.0. They compare two complete configurations. The baseline uses Volta v14 Standard RU with its built-in draft. The second uses a separately tuned draft and compact vocabulary together with prefix lookup, compact selection and checked sampling. Installing the release alone does not reproduce the tuned weights. The [runtime guide](../swift-volta.md#external-mtp) explains the independent options.

## Decode throughput

| Workload | Pairs | Tokens per side | Base tok/s | Optimized tok/s | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Russian prompts, up to 2,048 output tokens | 48 | 64,545 | 215.34 | 223.75 | +3.90% |
| Temperature zero, fixed 384-token controls | 12 | 4,608 | 246.98 | 253.71 | +2.73% |
| Copy a table and edit code | 2 | 1,231 | 337.82 | 388.36 | +14.96% |
| Repeated prompt with and without prefix caching | 2 | 768 | 384.01 | 384.23 | +0.06% |
| Short chat API requests | 8 | 1,100 | 235.56 | 243.31 | +3.29% |
| Ignore EOS | 6 | 2,304 | 176.24 | 227.56 | +29.12% |
| Block three token IDs | 6 | 2,304 | 153.69 | 198.01 | +28.83% |
| Soft logit bias | 6 | 2,158 | 177.07 | 230.12 | +29.96% |
| 128-token reasoning budget | 7 | 3,161 | 185.52 | 239.79 | +29.25% |
| Function definitions with automatic tool selection | 7 | 3,535 | 178.07 | 182.39 | +2.42% |
| Presence penalty 0.1 and frequency penalty 0.06 | 7 | 3,747 | 151.47 | 220.96 | +45.88% |
| Streaming chat responses | 7 | 3,650 | 220.97 | 228.71 | +3.50% |
| Additional Russian and English prompts | 12 | 12,982 | 233.91 | 238.14 | +1.81% |
| English prompts, three also in the mixed set | 6 | 6,565 | 248.65 | 251.61 | +1.19% |
| Repetitive code edits | 4 | 2,191 | 340.56 | 379.44 | +11.42% |
| Multi-turn dialogue | 8 | 8,028 | 226.35 | 227.70 | +0.60% |
| 4,107 and 10,842 input tokens | 2 | 1,024 | 268.00 | 278.87 | +4.05% |
| 25,105 and 71,530 input tokens | 2 | 1,024 | 267.56 | 270.06 | +0.93% |
| Logit bias edge cases | 24 | 6,133 | 176.18 | 200.47 | +13.79% |
| Penalty settings and window sizes | 28 | 7,158 | 149.40 | 184.92 | +23.78% |
| Short output limits from 2 to 128 tokens | 18 | 457 | 179.43 | 186.86 | +4.14% |
| JSON schemas, budgets and mixed settings | 26 | 7,621 | 176.18 | 212.72 | +20.74% |
| Two questions about one image, vision on RTX 3060 | 2 | 123 | 229.78 | 239.98 | +4.44% |

Rates divide the sum of generated token counts minus one per request by the sum of server decode seconds. They exclude prefill, network overhead and idle intervals. The primary 48-prompt series used a Tesla PG500-216 (32 GiB Volta), Swift Qwen4-35B-A3B Q4_K_M, Russian guidance, MTP depth 3, high reasoning effort, seed 191616, temperature 0.5 and a 2,048-token limit with prompt caching disabled. The bootstrap resamples 48 request pairs with replacement 10,000 times. It cannot estimate hardware variation between runs. Small workloads, especially copying and vision, are illustrative.

## What matched

All **250 pairs** matched the recorded checks across 247 distinct request bodies and **146,417 generated tokens per side**. For 186 completions, the comparison includes token-ID and text digests, reasoning and final portions, lengths and stop reasons. The 64 chat requests use message and reasoning checks, including tool names and arguments, excluding generated tool call identifiers. Three English prompts occur in two suites.

Of the main 48 outputs, 29 reached EOS. The 2,048-token limit stopped 19, including seven during reasoning. Agreement covers the observed portion only. These tests do not score correctness. The largest input had 71,530 tokens. The configured 524,800-token window was not filled in this series.

## PCIe observations

During the seven penalty requests, median sampled GPU receive traffic fell from 767 to 47 MB/s and transmit traffic from 304 to 8 MB/s. Median GPU utilization rose from 75% to 95%. Nine baseline and six optimized samples met the utilization filter. During streaming, receive traffic was 46.5 MB/s on both sides. The roughly three-second sampling interval misses short peaks.

## Recompute the table

Run the following command at the repository root with Python 3.9 or later.

```bash
python3 docs/benchmarks/verify_benchmarks.py docs/benchmarks/swift-volta-v23.json
```

The [paired records](swift-volta-v23.json) contain timings, counts and outcome fingerprints. The [verification script](verify_benchmarks.py) checks the pairs and recalculates the summaries. Replaying the arithmetic requires no model. The records omit prompts and generated text, so this check cannot rerun inference or grade answers.
