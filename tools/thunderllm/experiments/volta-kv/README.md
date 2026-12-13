# SM70 value-cache read experiment

This measures one synthetic attention primitive. One query reduces 256-wide value rows with fixed positive weights, normalized by their sum. Both paths use the same FP32 reduction tree. The baseline uses ThunderLLM's Q8_0 blocks and the rounding rule from `ggml/src/ggml-cuda/cpy-utils.cuh`. The candidate uses separate E4M3FN codes and UE8M0 scales, one scale per 128 values. Each row costs 272 bytes for Q8_0 and 258 bytes for scaled FP8.

The experiment reimplements the following ideas from [NInfer Volta, revision ccad49b](https://github.com/drcain1/ninfer-volta/tree/ccad49ba1236aeff0fc82e5d806bde1aa9250775).

- [Value packing](https://github.com/drcain1/ninfer-volta/blob/ccad49ba1236aeff0fc82e5d806bde1aa9250775/src/ops/kv_cache/kernels/fp8.cuh) with two scale groups per 256-wide head.
- [Volta FP8 expansion](https://github.com/drcain1/ninfer-volta/blob/ccad49ba1236aeff0fc82e5d806bde1aa9250775/src/ops/softmax_attention/qsa/sparse_gqa/v100/volta_hmma_q16.cu#L31-L72) via paired half values. This version returns FP32 pairs and uses an FP32 fallback for extreme scales.

## Run

From the ThunderLLM root, with CUDA 12.8 and an idle SM70 device selected via `CUDA_VISIBLE_DEVICES`, run

```sh
dir=tools/thunderllm/experiments/volta-kv
nvcc -std=c++17 -O3 -arch=sm_70 -Iggml/src "$dir/pv.cu" -o pv
./pv > pv.csv 2> pv.log
python3 "$dir/verify.py" pv.csv
```

The Python checker requires NumPy. With no CSV argument it computes independent host reference errors and checks the bit expansion. The device test checks 254 finite codes at each of the 255 finite scale values before timing. Each CSV row reports mean microseconds per operation over 32 calls using CUDA events. Twelve pairs alternate the order after eight warmups per variant. Speedup is Q8_0 time divided by FP8 time. The checker reports the median of those paired ratios and tests relative L2 errors against the independent reference.

The packed cache, weights, scratch and output use about 141.5 MiB together, excluding CUDA context overhead. Packing, transfers and the FP64 host reference are outside the timed interval. The kernels access device memory only.

## Scope

The 4,096 to 262,144 rows describe contiguous synthetic V data for one head. Actual QSA selects sparse cells. This test excludes selection, K reads, basis transforms, softmax, model weights, speculation and token generation. Relative L2 measures quantization error in this weighted sum. Model-level quality requires a separate evaluation.

The generic `F8_E4M3` cache in ThunderLLM has different scaling, and the Qwen4 and DFlash guards in `src/llama-context.cpp` remain intact. A model test would need scaled cache allocation, row writes, state copy/restore, QSA decode and prefill readers, and consistent target and draft handling. This standalone program changes no server defaults.
