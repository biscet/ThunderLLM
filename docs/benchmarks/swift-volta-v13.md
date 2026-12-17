# Swift on Volta, v11 to v13

On 16 December 2026, the v13 kernels decoded **233.64 tokens/s** with Russian guidance and **227.66 tokens/s** with the original template. Including prompt processing and local HTTP, the same runs delivered **201.88** and **203.83 tokens/s** respectively.

[Download the measurements](swift-volta-v13.json) · [Set up the Swift profile](../swift-volta.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="swift-volta-v13-dark.png">
  <img src="swift-volta-v13-light.png" alt="V100 decode rates for Russian guidance and the original template rose by 13.12% and 12.76% from v11 to v13." width="720">
</picture>

## Fixed-length generation

The labels v11, v12 and v13 identify ThunderLLM development builds based on `364ec05`. All three used the same Swift-Qwen4-35B-A3B Q4_K_M weights with LangLeak v1 and Russian Fix merged. The tests ran on Ubuntu with a 32 GiB Tesla PG500-216 and a 12 GiB RTX 3060, one slot, pinned host memory for per-layer embeddings, Q8_0 KV caches and a Q8_0 output head. MTP proposed up to three tokens using 120,864 draft rows. Verification used all 248,320 rows.

| Template | v11 tok/s | v12 tok/s | v13 tok/s | Gain over v11 | v13 runs, tok/s | Drafts accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Russian guidance (`ru`) | 206.53 | 220.68 | **233.64** | +13.12% | 234.83, 232.45 | 60.60% |
| Original (`turbo`) | 201.90 | 217.56 | **227.66** | +12.76% | 227.65, 227.67 | 57.43% |

Each run started with a 64-token warm-up. The same 12 English and Russian tasks then generated exactly 384 tokens each, with temperature zero, seed 41 and prompt reuse disabled. Each template had one fresh v11 baseline run and two runs each of v12 and v13. The earlier two-run v11 results were 206.27 and 200.92 tokens/s. The v11 `turbo` process loaded a profiling library and started tracing after the timed run.

Decode speed counts 383 tokens per response and divides by total decode time. End-to-end speed counts all 384 tokens and divides by total request time. Both exclude model loading and warm-up. The [JSON](swift-volta-v13.json) includes individual task timings. For example, the two `ru` runs produced 24 responses in 39.343081 seconds of decode time, giving `24 * 383 / 39.343081 = 233.64` tokens/s.

All 48 v13 responses decoded faster than their v11 counterparts. All 18,432 token IDs and the MTP proposal and acceptance counts matched within each template.

## Chat with natural stopping

| Template | Requests per run | Runs | Temperature | v11 tok/s | v12 tok/s | v13 tok/s | v13 seconds per run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ru` | 14 | 2 | 0.5 | 179.22 | 191.27 | **202.75** | 32.86 |
| `turbo` | 64 | 1 | 1.0 | 209.69 | 224.79 | **234.64** | 119.37 |

Compare stages within each row. The templates used different tasks and seeds. Both requested high reasoning effort with no separate reasoning limit. The chat and long-input comparisons use the earlier v11 trials.

A separate retrieval request recovered all three identifiers from 19,767 input tokens. Across the 79 main requests and 15 repeats, all stages matched on answer text, reasoning hashes, lengths, stop reasons and MTP counts. Each passed 20 of 20 passage questions and 33 of 34 Python tasks. MBPP 277 failed throughout. These checks cover only the tested inputs and seeds.

## Long inputs and memory

Each stage ran each input once with `turbo`, generating the same 384 tokens per input.

| Prompt tokens | v11 tok/s | v12 tok/s | v13 tok/s | v13 prompt processing | v13 total request time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 19,599 | 217.49 | 230.07 | 239.95 | 10.28 s | 11.89 s |
| 56,389 | 193.59 | 204.19 | 213.04 | 29.54 s | 31.36 s |

Prompt processing dominated the longer request. Its total time fell from 31.45 s to 31.36 s. The v13 service peaked at 13,250 MiB of host memory during the `turbo` session, leaving about 62 MiB under its 13 GiB limit. It used no swap. These tests did not fill the 524,800-token window or evaluate vision quality.

Six separate requests with prompt reuse enabled produced matching token hashes and draft counts at all stages. Repeated requests reused 903 or 3,255 tokens. Across 49 CUDA comparisons, the v11 and v13 outputs matched byte for byte over 779,663,384 bytes per stage.
