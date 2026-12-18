# Volta v14 on Swift-Qwen4-35B-A3B

On the 12-task Russian-guidance run, **Standard decoded 247.02 tokens/s** and **Fast decoded 268.58 tokens/s**. Standard reproduced every recorded answer and reasoning hash from v13. Fast produced different answers on 52 of 79 requests. The two profiles took almost the same time to read a long prompt.

These are archived development runs from December 16–17, 2026 on a Tesla PG500-216 (32 GiB Volta) and RTX 3060 (12 GiB). The input tensors were the merged Swift Q4_K_M weights used in [Q4-VOLTA](https://huggingface.co/biscet/Qwen4-35B-A3B-Q4-VOLTA). Fast converted the projections during loading. The numbers describe that experiment. The packaged runtime and an offline conversion have no separate GPU timing here.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="swift-volta-v14-dark.png">
  <img src="swift-volta-v14-light.png" width="720" alt="V100 generation and uncached prefill on v13, v14 Standard and v14 Fast">
</picture>

## Generation

| Workload | v13 | v14 Standard | v14 Fast | Fast vs Standard |
| --- | ---: | ---: | ---: | ---: |
| Russian guidance, 12 × 384 | 231.54 | 247.02 | **268.58** | +8.73% |
| Russian guidance, 8 × 512 new tasks | 213.94 | 223.56 | **244.42** | +9.33% |
| Original template, 12 × 384 | 227.66 | 239.79 | **269.84** | +12.53% |
| After a 19,734-token input | 197.68 | 218.05 | **255.84** | +17.33% |
| After a 56,524-token input | 223.64 | 234.54 | **265.37** | +13.15% |
| Including prompt and HTTP, 12 × 384 with guidance | 199.75 | 217.73 | **233.68** | +7.33% |
| Including prompt and HTTP, 8 × 512 with guidance | 197.75 | 208.23 | **225.69** | +8.38% |

Rates are in tokens/s. Against v13 the main Fast result increased by 37.04 tokens/s (+16.00%). Against Standard the increase was 21.56 tokens/s. Both v14 profiles include changes to the draft path and CUDA kernels. Their difference also includes fused Q8_0 kernels, so these runs cannot isolate the effect of storing Q8_0 bytes on disk.

## Prefill without prefix reuse

| Input | v13 tok/s | Standard tok/s | Fast tok/s | Fast vs v13 | Fast vs Standard |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12 short prompts with guidance | 1,210.80 | 1,492.89 | 1,463.74 | +20.89% | −1.95% |
| 19,734 tokens | 1,920.33 | 2,684.44 | 2,668.73 | +38.97% | −0.59% |
| 56,524 tokens | 1,946.97 | 2,667.01 | 2,651.27 | +36.17% | −0.59% |

Processing 56,524 tokens took 29.03 s on v13, 21.19 s on Standard and 21.32 s on Fast. Each long input was measured once per profile. A 0.13 s difference in a single run is weak evidence for choosing between the two profiles. The most consistent gain from Fast was in generation.

## Answers and reasoning

| Check | v13 | Standard | Fast |
| --- | ---: | ---: | ---: |
| Factual checks | 20/20 | 20/20 | 20/20 |
| Paired tasks | 12/12 | 12/12 | 12/12 |
| HumanEval | 16/16 | 16/16 | 16/16 |
| MBPP | 5/6 | 5/6 | 6/6 |
| All graded answers | 53/54 | 53/54 | **54/54** |
| Russian subset | 34/34 | 34/34 | 34/34 |
| English subset | 19/20 | 19/20 | 20/20 |
| Final answer identical to v13 | 79/79 | 79/79 | 27/79 |
| Reasoning hash identical to v13 | 79/79 | 79/79 | 4/79 |
| Total generated tokens over 79 requests | 30,047 | 30,047 | 28,570 |

Only `mbpp-277` changed from fail to pass. The 54 graded cases are a subset of the 79 replayed requests. The remaining requests cover prose, alternate seeds and long-context recall. A changed hash indicates a different sequence. It says nothing about whether the reasoning was better. In the 20 factual checks, all 20 final texts matched and only two reasoning hashes matched.

The archived runs used **no residual LoRA**. A later non-blind manual review covered 24 pairs of Russian writing samples. Ten prompts ran with and without Russian guidance, with different temperatures, and two more prompts ran at two seeds each. Standard was stronger in six pairs and Fast in one. Twelve pairs were comparable and both versions had issues in five. For example, Fast sometimes omitted a required detail or repeated an unnecessary correction. The remaining request retrieved three numbers from 480 records correctly on every profile.

This small development set does not establish a general quality advantage, equal bilingual fluency or a reduction in language mixing. The earlier language-mixing review covered the original merge. The full 524,800-token allocation and image understanding were outside this comparison.

## Protocol and data

- One slot, MTP-3, 64 warm-up tokens, temperature 0, seed 41, high reasoning effort, prefix reuse off and EOS ignored for timed generation. Natural-stop QA requests used their recorded sampling and stopping settings.
- For the primary set, the run counts were 4/3/4 with Russian guidance and 2/1/1 with the original template, in v13/Standard/Fast order. The latter v13 baseline came from December 16. The main 12 prompts were used in tuning. Eight additional prompts were run once per version.
- All three profiles used a Q8_0 output head and 120,864 draft IDs. The 130 backbone matrices were F16 in v13 and Standard. Fast fitted Q8_0 blocks. Draft proposals can change. Verification uses all 248,320 target rows.
- Decode throughput is `1000 × Σ(predicted_n − 1) / Σpredicted_ms`. Prefill is `1000 × Σprompt_n / Σprompt_ms`. End-to-end throughput is `Σpredicted_n / ΣHTTP_seconds`. These are ratios of totals across runs.
- The [per-request data](swift-volta-v14.json) contain counters, timings and hashes. Match QA cases by `request_sha256` because some IDs recur with different seeds. No reasoning text is distributed.
