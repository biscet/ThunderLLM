# Swift MTP checks

Run from the root of a full source checkout with a matching shared build. The host checks use synthetic inputs.

```bash
bash tests/swift-volta/v23/check.sh build/bin
bash tests/swift-volta/v23/sampler.sh build/bin
python3 docs/benchmarks/verify_benchmarks.py docs/benchmarks/swift-volta-v23.json
```

To test compact top-1 on an idle SM70 device, use `CUDA_VISIBLE_DEVICES=0 bash tests/swift-volta/v23/check.sh build/bin --cuda`. The script checks that the compact CUDA kernel ran.

To check a local Standard model and a matching draft without running inference, set `MODEL` to the first shard and `DRAFT` to the external GGUF. The loader test reads the draft tensors and checks every mapping in the two original shards. It does not read all the base weights. On Linux, use the same libllama and libggml as the server.

```bash
c++ -std=c++17 -UNDEBUG -Isrc -Iinclude -Iggml/include tests/swift-volta/v23/overlay.cpp \
  -Lbuild/bin -Wl,-rpath,"$PWD/build/bin" -lllama -lggml-base -lggml -o build/check-overlay
build/check-overlay "$MODEL" "$DRAFT"
```
