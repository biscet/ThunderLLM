# LibreChat with ThunderLLM

This integration targets LibreChat v0.8.8 at commit `e8f3be08623663d4ad7f7241e693c94469b63bb0` and `@librechat/agents` 4.0.1. The source patch, two runtime hooks, and loopback bridge can be installed from this directory. The configuration example uses environment substitutions.

## Install into a separate checkout

Run these commands from this directory. Use the resulting source tree for the usual LibreChat package builds or image build.

```sh
git clone --branch v0.8.8 --depth 1 https://github.com/LibreChat-AI/LibreChat.git LibreChat
python3 apply.py LibreChat
python3 apply.py LibreChat --apply
(cd LibreChat && npm ci && node patches/agents-4.0.1-context/apply.cjs)
```

The Python command checks the project revision and the full change before writing. Repeating it recognizes an already applied change. The Node package patch verifies the before and after hashes of its installed files. If using a multi-stage Dockerfile, apply the Node patch in the stage supplying the runtime dependencies after its final dependency install.

Merge the desired entries from `librechat.example.yaml` into the instance configuration. Set the API keys and OpenAI-compatible base URLs through the deployment environment. Match the context and output limits to the active model and the server's per-slot capacity. The Qwen example selects 131072 context, 32768 maximum output and xhigh reasoning. The model supports off, low, medium and xhigh. The GLM example selects 98304 context, caps output at 16384, drops persisted effort settings and disables template thinking. These entries implement the request policy. Model answer quality requires a separate evaluation.

For the Qwen bridge, launch `python3 bridge/bridge.py` in the same private network namespace as its caller or gateway. It binds to loopback on port 1235. `THUNDER_BRIDGE_PORT`, `THUNDER_SERVER_HOST`, and `THUNDER_SERVER_PORT` configure the listener port and native destination (loopback and port 1234 by default). Route the Qwen base URL through the bridge's `/v1` path. Route GLM to its own native endpoint. The bridge checks the active model alias and calculates Qwen's prepared input size using `/props` and `/v1/chat/completions/input_tokens`. Its guard caps output and reasoning, and returns a structured overflow error if the requested turn cannot fit. It supports SSE, cancellation, tool history and reasoning replay. Setting `THUNDER_BRIDGE_CONTROL_TOKEN` enables the optional authenticated control endpoint.

## Prefix reuse and helper scheduling

For a single interactive client using a two-slot native server, set `THUNDER_CHAT_COMPLETIONS_URL` to the exact URL receiving chat requests from LibreChat and preload the hook before LibreChat starts. With the LibreChat root as the working directory, append `--require=./api/server/controllers/agents/preload.cjs` to the existing `NODE_OPTIONS`. The two slots must each have enough context for their configured workload. The route must forward `id_slot` to ThunderLLM.

Foreground requests go to slot 0. Memory and title work goes to slot 1 after the foreground turn finishes and a short quiet interval elapses. This preserves the foreground KV prefix when the next turn shares it. Scoping defaults to endpoint `Bifrost`, model `qwen3.8-27b-q6k`, preset `qwen38`. The hook accepts corresponding `THUNDER_QWEN_ENDPOINT`, `THUNDER_QWEN_MODEL`, and `THUNDER_QWEN_PRESET` overrides. The native model's tokenizer and budget rules in the bridge and client separately recognize the original Qwen alias. Omit the slot URL for deployments with multiple interactive users sharing a server.

The selected preset defers eligible MCP tool schemas while preserving explicit tool settings. Explicit search opt-outs and greetings skip the first-turn presearch. Custom web search retains the configured tool, role permissions, agent capability and per-turn overrides. The client also warms the tokenizer before long Qwen inputs and recounts persisted long user text. The agents package counts replayed reasoning, reserves completion tokens and keeps tool-call pairs together during context reduction.

## Verify without a model

```sh
python3 -m unittest discover -s bridge
node --test test-latency.cjs
(cd LibreChat && node patches/agents-4.0.1-context/test-budget.cjs && node patches/agents-4.0.1-context/test-usage.cjs)
```

The bridge tests start local stub HTTP servers on ephemeral ports. For the Qwen template test, install Jinja2 and set `QWEN_CHAT_TEMPLATE` to the downloaded file. [Official template used in the test](https://huggingface.co/Qwen/Qwen3.8-27B/resolve/37561816e66b5b9153b1b64c10968c18c1e6f4a0/chat_template.jinja). The slot test replaces fetch with an in-memory recorder.

The client patch includes focused Jest suites in the API, data-provider and client workspaces. They cover permission-scoped search and presearch, subagent and summarization isolation, stream usage, model-aware parameter settings, and the reasoning menu. Upstream license notices are in `licenses/`.

### Check native prefix reuse on CPU

Set `SERVER` to the built ThunderLLM `llama-server` executable and `STORIES_GGUF` to the public stories260K model file. The fixture used for this test has SHA-256 `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`. [Download the pinned fixture](https://huggingface.co/ggml-org-dev/stories260K/resolve/4fb9893521c60d5a5aea336c7d60e1c09dd39d4c/stories260K.gguf).

With Python 3 and Node 22 or newer, run the following command from this directory. The test starts its own bridge and native server on temporary loopback ports. It runs one foreground turn, one helper title request and a follow-up that shares the foreground prefix. It checks all three chat responses, the helper's quiet interval, native slot order (0, 1, 0) and the number of prompt tokens actually reused.

```sh
python3 tests/verify_reuse.py --server "$SERVER" --model "$STORIES_GGUF"
```

Add `--openai-sdk "$LIBRECHAT_NODE_MODULES/openai"` to exercise streaming through the installed OpenAI JavaScript SDK. The fixture uses the original Qwen alias to engage the integration. A small lifecycle adapter invokes the same hook as LibreChat's AgentClient. This verifies the transport and slot protocol on CPU. The model's Qwen-specific output quality and CUDA placement require separate runs with the intended artifacts.
