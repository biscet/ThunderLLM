# V100 integration, 2026-11-25

This branch combines upstream llama.cpp `abca6920035ed77c1d80eaf23d066e9d3a7c5b23`
with the V100 fork snapshot `7e60da8311e34819b336937fd91284bdca317867`
from https://github.com/1115714829/llama.cpp-v100 (2.0.1.2).
The fork snapshot has unrelated Git history; its known upstream base is `620d2225c`.
The integration therefore uses an explicit-base three-way source merge, followed by API adaptation.

The original llama.cpp-v100 guides are available in [English](docs/v100/README.en.md) and [Chinese](docs/v100/README.md), with the [V100 changelog](docs/v100/CHANGELOG.en.md).

EAGLE4 chain drafting is ported from https://github.com/quimmedes/cafe-llama.cpp
at `37025cc90480b0250b5d45e3a723b2721c8d893c`.
The port covers architecture metadata, model loading and graph, feature normalization,
optional low-rank output head, speculative-type detection and server argument handling.
The upstream speculative implementations remain available.
Cafe's multi-path token-tree verifier is not included in this branch.

The imported V100 changes include quantized skinny GEMM (including Q8_0), grouped
verification attention, D256 prefill attention, chunked GDN, fused normalization and
expert operators, expert storage and routing, host streaming, tensor/sequence/expert
parallel paths, topology and NUMA planning, scheduler pipeline/staging, speculative
hidden-state transport and device sampling, draft windows, server scheduling and
checkpoint persistence, multi-GPU multimodal weight placement, and deployment tooling.

Compatibility choices:

- Retain the complete V100 CUDA graph/fusion engine. Incorporate upstream current
  operation interfaces and graph compute flags around it.
- Select the V100 MTP sink driver only for architectures advertising the sink
  contract (Qwen4). Keep current upstream MTP for the other architectures, including
  Qwen3.8.
- Keep complete V100 and upstream MMQ/MMF implementations in separate translation
  units. V100 MMQ lives in `v100_mmq`; the V100 CUDA dispatcher selects it.
- Keep the upstream normalization and GDN entry points, alongside separate V100
  fused implementations. Reject the V100 GDN fusion when upstream replay inputs exist.
- Preserve upstream MoE cache miss handling (including CPU computation). Use the
  V100 expert-store path when that separate context cache is absent.
- Preserve upstream compact KV row masks. The V100 head-group boundary occupies
  op-parameter slot 7, leaving upstream indexed-bias slot 5 and assist-capability slot 6 intact.
- Keep upstream and V100 backend test suites as separate executables. The obsolete
  DIAG_MASK_INF tests were removed from the V100 suite because the operation no
  longer exists in the current GGML API; upstream tests cover the current TRI op.
- Adapt V100 multi-GPU vision placement to the current MTMD loader and buffer
  ownership rather than reactivating the obsolete `clip.cpp` loader.

Build and validation results are recorded by the accompanying task artifacts.
Hardware-specific paths require appropriate hardware: a V100 plus RTX 3060 does
not establish multi-V100 NVLink, POWER9 or six-GPU performance/correctness.

The numerical checks cover repacked quantized weights, GDN, uniform and nonuniform
grouped attention, attention range masks, fused normalization, expert-store and MoE
operators, padding, and upstream compact KV-row attention on RTX 3060. Compact
KV-row attention retains upstream's Turing-or-newer CUDA requirement; indexed-bias
Flash Attention remains unsupported by upstream CPU and CUDA backends. Unsupported
cases are recorded separately from executed numerical checks.

Serving checks cover MTP and EAGLE4 slot save/restore, two concurrent slots, JSON
schema output, Python output, required tool calls, DFlash2, and vision weights
distributed across the V100 and RTX 3060. These checks do not establish quality
for every imported architecture or performance at a fully populated 131K context.

## EAGLE4 usage

Pass `--model-draft /path/to/Qwen3.8-27B-EAGLE4-Q2_0.gguf`
and `--spec-type draft-eagle4`. The draft must match the target model.
The production default is selected after matched benchmark and quality checks.

## Source licenses

The V100 snapshot includes its original GPL-3.0 license and attribution. Upstream
and cafe-derived MIT source retains the associated copyright/license notices.
See `LICENSE`, `licenses/LICENSE-cafe-llama.cpp` and the vendored CUTLASS notices.
