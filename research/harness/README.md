# GPU placement study

From this directory, preview the pinned Qwen3.8-27B-UD-Q6_K experiment with Python 3.

```sh
python3 scripts/bench.py single-v100
python3 scripts/bench.py layer
python3 -m unittest discover -s tests
```

The example config uses placeholders. To reproduce the controlled series on an idle Linux CUDA host, copy `configs/host.json` outside the repository. Set the server and model paths, both device UUIDs in V100/RTX order, the synthetic corpus path, and the SHA-256 of the specific server build. Pass that file with `--config`. Only `--execute` loads weights. Execution enforces the historical target and placement rules, checks GPU occupancy, and records the binary, loaded libraries and actual model buffers. Single V100 and layer split are the two supported controlled runs. Other presets describe plans.

Run data can contain local paths, command lines, device IDs and model responses. Keep output outside version control using `--output`.

## Offline Stage 2 and Stage 3 exports

The archived study analyzers consume the original directory formats. They accept explicit input and output paths. Use a separate output directory. The programs read supplied inputs and write derived JSON and CSV there. Stage 2 also supports figures. Derived data can retain source error messages, device identifiers, timing traces and tool metadata. Use a local output directory for private inputs.

```sh
python3 scripts/analyze_stage2.py --study "$STAGE2" --output "$EXPORT2" --no-figures
python3 scripts/analyze_stage3.py --study "$STAGE3" --output "$EXPORT3" \
  --config "$STAGE3_CONFIG" --selection "$REPLAY_SELECTION"
```

Stage 2 expects an immutable manifest or active-manifest pointer, controlled and agent block attempts, and optional bandwidth and closure records. The study protocol defines the ABBA cells and complete-series counts. For an interrupted series add `--partial` to label the descriptive export. `stage2_evidence.py` reproduces the original R2 exception for 60 specifically pinned observations. It verifies the original manifest, trial and log hashes and preserves the missing-final-maps classification. NumPy 2, SciPy and Matplotlib are required. The archived pinned versions are NumPy 2.3.5, SciPy 1.16.3 and Matplotlib 3.10.8.

Stage 3 needs only Python's standard library. The study root contains its replay and long-context records, native runtime qualifications, telemetry and worker status. Provide that run's configuration JSON (including `long_input_lengths`) and replay selection JSON (including `traces`). The fixed historical schedule determines missing cells. The export keeps failed qualifications separate and leaves energy unavailable when there is a telemetry gap.

## CUDA bandwidth studies

```sh
python3 scripts/bandwidth.py
python3 scripts/shared_bandwidth.py
python3 scripts/bandwidth_telemetry_supplement.py
```

These commands print their plans. The single-transfer CUDA program measures host-to-device, device-to-host, simultaneous directions, optional peer copies and explicit host staging. The shared-bandwidth program measures both boards concurrently at 16, 64 and 256 MiB. Both paired wrappers reuse the harness GPU inventory, environment and library checks, and validate destination buffers after timing.

For a separate hardware run, configure both physical GPU UUIDs and any library path in a local copy of `configs/host.json`. The GCC-compatible host compiler, Linux NVIDIA tools and a CUDA toolkit capable of compiling SM70 and SM86 are required. Give the selected wrapper `--execute --config "$CONFIG" --output "$NEW_OUTPUT" --nvcc "$NVCC"`. Use a fresh output directory per combination of source, hardware and settings. The shared series can recover completed measurements from its own prior attempts.

The optional NVML sampler supports one read-only probe with `--execute --config "$CONFIG" --probe`. Continuous sampling accepts `--study` for the immutable manifest and progress stream, `--output` for the local telemetry directory and an optional `--stop-file`. It waits for the recorded inference-complete event unless the operator chooses `--start-now`. The sampler records NVML counters independently of the timed transfer loops.
