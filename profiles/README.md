# Native CUDA launch profiles

Run the commands below from this directory. They print JSON containing the exact argument vector and environment overrides. Supply local paths to the built CUDA server, models and sidecar files. Use the same main/auxiliary order when selecting devices. A GPU index or full UUID can be used for each selector.

## Qwen3.8 27B Q6_K with DFlash2

```sh
python3 launch.py qwen131k --server "$SERVER" --devices "$MAIN_GPU,$AUX_GPU" \
  --model "$MODELS/Qwen3.8-27B-UD-Q6_K.gguf" \
  --mmproj "$MODELS/mmproj-Qwen3.8-27B-Q8_0.gguf" \
  --draft "$MODELS/Qwen3.8-27B-DFlash2-Q4_K_M.gguf" \
  --log "$LOG_DIR/qwen-native.log"
```

This profile uses one 147456-token unified KV pool across two slots. Each slot can use up to 131072 tokens within that shared pool. The main GPU is a 32 GiB V100 (SM70). The auxiliary GPU is a 12 GiB RTX 3060 (SM86). Target layers run on the V100, with token embeddings and the vision projector on the RTX. The five-token DFlash2 draft uses the RTX and places its input projection and encoder output norm on the V100. Eight tuned runtime environment switches, F16 KV, direct I/O, the sampler, batch sizes and tensor placement are recorded in `qwen131k.json`. LibreChat's interactive and helper slots use the same persistent server.

## GLM 5.3 Flash Q5_K_M with n-gram speculation

```sh
python3 launch.py glm98k --server "$SERVER" --devices "$MAIN_GPU" \
  --model "$MODELS/GLM-5.3-Flash-35B-A18B-Q5_K_M.gguf" \
  --ngram "$MODELS/glm-q5-extra-1B.ngram" \
  --template "$MODELS/chat-direct-low.jinja"
```

The V100 holds one 98304-token slot with F16 KV, a two-token n-gram draft, the Extra 1B lookup cache, and the direct-answer template. The selected engine includes the GLM router normalization epsilon of 1e-20. The example uses its observed greedy decoding settings. The 34B training model has a different identity.

Both configurations bind to loopback. Default ports are 1234 for Qwen and 19653 for GLM. Use `--port` to change the listener and repeated `--library-dir` to prepend native and CUDA runtime library directories when the build requires them.

An operator can add `--execute` after reviewing the plan on an idle CUDA host. Execution checks the pinned Qwen target or GLM template digest, resolves the selected GPUs, checks compute capabilities and active CUDA clients, and runs the binary in the foreground. An occupied device aborts the launch. The launcher leaves service control to the operator. Supply a CUDA-enabled ThunderLLM build with the kernels and runtime options listed in the profile.

## Provenance and verification

The Qwen arguments come from `raw/selected-split/launch-check-only.json` in the November 27, 2026 speed-cache study. Environment switches and GPU ordering were cross-checked against its `profile/qwen-config.json`, `profile/trial.json`, and `profile/profile-receipt.json`. The December 1, 2026 GLM `epsilon-active-deployment.json` records the selected process arguments, context and live slot. The corresponding unit supplied PCI bus ordering and disabled scheduler debug. Paths, device identities and log destinations are local inputs. Distribution of the weight files, projector, draft, lookup cache and direct-answer template is separate.

```sh
PYTHONDONTWRITEBYTECODE=1 THUNDER_SERVER_HELP_BINARY="$SERVER" python3 -m unittest -v test_profiles
```

The tests render both plans using local fixtures, check simulated busy and mismatched devices, and compare every requested option with the supplied binary's help. They make no inference requests.
