# Native regression probes

These standalone programs reproduce checks from the Volta mixed-quantization
and long-context attention experiments. Run them outside the serving process.
They do not install kernels or change server settings.

## Build on Linux

From the repository root, set `BUILD` to the absolute path of a matching
shared CUDA build with `GGML_BACKEND_DL=OFF`. Set `OUT` to a new directory
outside the checkout. Build each probe against the same revision as its libraries.

```bash
umask 077
mkdir "$OUT"
for probe in model_correctness attention_probe; do
  c++ -std=c++17 -O2 -Iinclude -Iggml/include "research/probes/$probe.cpp" \
    -L"$BUILD/bin" -Wl,-rpath,"$BUILD/bin" \
    -lllama -lggml -lggml-cuda -lggml-base -o "$OUT/$probe"
done
```

Use one idle CUDA device. Select it locally via `CUDA_VISIBLE_DEVICES` and
unset `GGML_CUDA_ENABLE_UNIFIED_MEMORY`. Check the backend and device in the
local logs. Keep logs, captures and token files private. Backend logs can
include device details and model paths. State and token IDs can reveal input
and output text.

## Model logits and recurrent state

Set `MODEL` to a local GGUF and `IDS` to a file with at least 160
whitespace-separated token IDs from its vocabulary. The probe uses the
first 160 IDs and requests all layers on the GPU, F16 KV and Flash Attention.
Both passes clear sequence memory, process a 128-token prefix and score 32
fixed next tokens against the full vocabulary.

```bash
"$OUT/model_correctness" "$MODEL" "$IDS" "$OUT/model"
```

The default also captures the partial recurrent state and 16 greedy IDs
starting at the final scored position. This mode requires a recurrent payload
larger than 4096 bytes. For logits alone, append `--logits-only`.

Run each build separately with the same model and token file. Set `A` and
`B` to the two model output directories. The comparator checks the scored
targets. Verify the model and input prefix separately because the logit
files omit both.

```bash
python3 research/probes/compare_logits.py "$A/logits.bin" "$B/logits.bin"
python3 -B research/probes/test_compare.py
```

The Python check compares both builds and both resets with the experimental
[tolerances](thresholds.json). Exit codes are 0 for success, 1 for invalid
input and 2 for a numerical mismatch. The JSON reports differences and
positions without token IDs or hashes. To check exact state and greedy
agreement separately, compare all four captures of each type.

```bash
for kind in state greedy; do
  for dir in "$A" "$B"; do
    for pass in 0 1; do
      cmp "$A/logits.bin.pass0.$kind" "$dir/logits.bin.pass$pass.$kind" || exit 1
    done
  done
done
```

Byte comparisons require compatible state formats. These short checks do
not establish task accuracy, throughput or long-context correctness.

## Attention

```bash
"$OUT/attention_probe" 8192 "$OUT/attention"
```

The synthetic graph uses head dimension 256, 24 query heads and 4 KV heads.
Choose a padded KV length from 2048 to 131072 in multiples of 256. Default
query counts are 1–4. Append `wide` for 5–8 or `prefill` for 128, 256 and
512. The `dense` and `wide-dense` modes encode the same visibility ranges
in F16 instead of the compact I32 mask.

Compare corresponding `rows-*.f32` files from separate runs with `cmp`.
The program rejects nonfinite output and prints synchronized graph times
after one warmup. Only the final output per shape is saved. These times
exclude model execution outside the graph.

## CPU top-1 probabilities

```bash
c++ -std=c++17 -O2 -Itools/server research/probes/fast_top1.cpp -o "$OUT/fast_top1"
"$OUT/fast_top1"
```

This compares the server fast path with a reference partial sort on synthetic
logits, including ties and floating-point edges. Optionally supply one or
more `logits.bin` files with a vocabulary of 248320 to add captured rows
and timing comparisons. Exit 77 means the build lacks the fast path, which
requires libstdc++ and strict binary32 arithmetic.
