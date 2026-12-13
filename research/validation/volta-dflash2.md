# Qwen4 256K text generation on Volta

The [DFlash2 profile](../../profiles/README.md#qwen4-256k-with-dflash2-and-gpu-resident-ple) runs Qwen4 35B A3B UD-Q4_K_M and a Q8_0 draft on a 32 GiB V100. An RTX 3060 12 GiB holds the 10,986.57 MiB PLE table. This text layout leaves both KV caches in Q8_0 on the V100. The [512K vision profile](../../profiles/qwen4-512k-vision.json) uses the second GPU for the image projector and pins PLE in host memory.

## Results

These measurements compare variants built from [2a2ce56](https://github.com/biscet/ThunderLLM/commit/2a2ce56830583a03cfc9ac0ce96de41cccec98d5) on 12 December 2026, before the [MTP verification and QSA input changes](qwen4-decode.md). They measure different workloads and memory layouts. Use the controls in each report for comparisons.

Each cell shows median generation speed in tokens/s for three greedy continuations of 192 tokens. Each trial restored a prefix, processed the remaining 1,024 tokens and generated text. The rates exclude prefix restoration and prompt processing. Native MTP and DFlash2 used separate snapshots. K is the maximum number of draft tokens per step.

| Draft and CUDA options | 8K | 128K | 256K |
| --- | ---: | ---: | ---: |
| MTP K=3, reference | 80.46 | 79.20 | 72.65 |
| MTP K=3, reference repeat | 80.54 | 79.02 | 72.21 |
| MTP K=3, fused MoE with buffer guard | 82.05 | 80.74 | 73.91 |
| DFlash2 K=3 | 78.90 | 81.46 | 78.53 |
| DFlash2 K=3, fused MoE | 81.87 | 83.93 | 80.38 |
| MTP K=2 | 89.66 | 82.55 | 76.91 |
| DFlash2 K=2 | 91.92 | 83.10 | 81.45 |
| DFlash2 K=2, fused MoE | 94.47 | 85.15 | 82.09 |

At each K, fused DFlash2 matched native MTP on all nine timed continuations. Switching from three to two proposals changed every continuation. The profile defaults to K=3. The 256K gain from fusion alone was 2.36% at K=3 and 0.79% at K=2. The reference repeat differed by 0.61% at 256K. The measured peaks for both fused DFlash2 configurations were 26,706 MiB on the V100 and 11,123 MiB on the RTX 3060.

Both fused configurations retrieved the three embedded keys at each depth. At 256K, both and the MTP reference failed a subtraction task with reasoning off and answered correctly with low reasoning. These tests cover a single text stream. The [run summary](volta-dflash2.csv) includes pilot runs, min/max rates, draft counts, recall and memory. Its `equal` column counts matches to the K=3 reference, including for the K=2 trials. The initial `moe` and DFlash2 timing runs preceded the guard against using temporary expert banks. The `guarded` row records the native MTP rerun with that check. The final launcher passed six separate task checks including two 256K questions with low reasoning. The code check accepted a valid Python lambda as well as a function definition.

## Runtime switches

These paths adapt ideas from [NInfer Volta at ccad49b](https://github.com/drcain1/ninfer-volta/tree/ccad49ba1236aeff0fc82e5d806bde1aa9250775) to GGUF. Each switch is off in the runtime by default. The DFlash2 profile turns on only the first of these four switches. It clears the other three from the inherited environment.

| Set before startup | Scope | Result in the 256K MTP K=3 trial |
| --- | --- | ---: |
| `GGML_CUDA_SM70_MOE_DOWN=1` | [Fuse eight down projections and their weighted reduction](../../ggml/src/ggml-cuda/mmvq.cu) for one to four tokens with eligible local Q5_K or Q6_K expert banks. | 73.91 tokens/s |
| `GGML_CUDA_SM70_QSA_VMAX=1` | [Share a V scale maximum across 16 lanes](../../ggml/src/ggml-cuda/qsa.cu) in the Q8_0, 8:1 sparse prompt kernel. | 72.43 tokens/s |
| `GGML_CUDA_VOLTA_GRAPH_REPLAY=1` | [Reuse a validated CUDA decode graph](../../ggml/src/ggml-cuda/ggml-cuda.cu) when its scheduler ID and layout remain stable. | 72.34 tokens/s |
| `THUNDER_MTP_REUSE_ACCEPTED=1` | [Reuse the captured hidden row](../../common/speculative.cpp) after a full draft match on a single sequence. A partial match captures the corrected row. | 72.39 tokens/s |

Only the fused projection consistently improved decode in these single-switch trials. The [operator probes](../probes/volta/probe.cpp) compare output bytes for 16 MoE cases and three QSA lengths. From the repository root, select an idle V100 and set `CUDA_VISIBLE_DEVICES` to its UUID. With a CUDA build in `build`, run the following command using a fresh output directory.

```sh
bash research/probes/volta/probe.sh "$PWD" "$PWD/build" "$(mktemp -d)"
```

The [scaled FP8 value-cache experiment](../../tools/thunderllm/experiments/volta-kv/README.md) runs separately. At 262,144 rows the median reduction time fell from 194.34 to 177.66 microseconds while relative L2 error rose from 0.00666 to 0.02174. The [measurements](../../tools/thunderllm/experiments/volta-kv/pv.csv) cover one synthetic operation. All model runs above used Q8_0 caches.
