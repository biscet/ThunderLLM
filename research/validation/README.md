# Runtime integration checks

## CPU server

The native Apple Silicon CPU build produced the server, CLI, quantizer and Whittle capture tool with both GPU backends disabled. Of 35 selected CTest cases covering tokenizers, server and scheduler behavior, 34 passed. The scheduler backend-selection test returned its hardware skip. The other scheduler, expert-store and KV tests ran on CPU.

On a loopback server with the public stories260K fixture and two slots, the OpenAI chat endpoint generated four tokens. The input-token endpoint counted 46 tokens in the formatted test turn. Native foreground, background and continuation requests were assigned slots 0, 1 and 0 respectively. The continuation reused 94 positions. This exercises the server contract on a small CPU model.

## CUDA compilation

An isolated Linux/aarch64 build used CUDA 12.9.86. Twenty CUDA translation units produced 38 native SM70 and SM86 images inspected with `cuobjdump`. The selection includes the CUDA dispatcher, top-k routing, Lightning Indexer, recurrent operators, conversion, attention, fused experts and communication paths. The combined objects passed a relocatable link. The [compile receipt](cuda-compile.json) records per-source and per-object SHA-256 values, architecture coverage and flags. Full executable linking and generation on a CUDA device require a separate check.

## Model tools and clients

- The native GGML copy quantizer reproduced the original output byte-for-byte on ten GGML types. The gold scorer produced finite loss and the graph tracer recorded 185 distinct tensor names on a small CPU fixture.
- Both native launch profiles passed CLI argument checks against the built server. Their tests exercise artifact pinning and rejection of occupied devices.
- The LibreChat patch applied to its pinned version. The affected client, API and data-provider suites passed 722 tests in total. The bridge passed 31 tests with its optional template supplied. The JavaScript slot hook and agents package budget checks ran separately.
- With a fixture client invoking the LibreChat hook, three real chat requests passed through the bridge to the two-slot CPU server. The helper waited for the foreground turn to release its slot. The server recorded slots 0, 1, 0. On the continuation it reused 154 of 210 prompt tokens and evaluated the remaining 56. The same slot route and cache counts were observed with JSON and streamed SSE via OpenAI SDK 5.8.2. The check used stories260K under the expected route alias.
- An offline Stage 3 replay reproduced the 30 primary statistical cells. It contained 55 observations, including 54 qualified observations.

The numerical model comparisons in the [research tables](../README.md) belong to their original runs. These integration tests measure software behavior and compilation coverage.

## Run the CPU checks

From the repository root, build the test binaries and run the argument parser, chat template and server component tests. This uses a separate build directory from the CUDA build.

```sh
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF \
  -DGGML_METAL=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build-cpu --parallel --target llama-server test-arg-parser test-chat-template test-server-component
ctest --test-dir build-cpu --output-on-failure -R '^test-(arg-parser|chat-template|server-component)$'
THUNDER_SERVER_HELP_BINARY="$PWD/build-cpu/bin/llama-server" python3 -m unittest discover -s profiles
```

To exercise two-slot prefix reuse end to end, use the CPU server with the [LibreChat regression test and its small public fixture](../../integrations/librechat/README.md#check-native-prefix-reuse-on-cpu).
