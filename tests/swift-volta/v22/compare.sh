#!/usr/bin/env bash
# Compare the same synthetic inputs across v13 and v14 on an idle SM70 device.
set -euo pipefail
if [[ $# != 1 || -z ${CUDA_VISIBLE_DEVICES:-} ]]; then
    echo "Usage: CUDA_VISIBLE_DEVICES=0 bash $0 build/bin" >&2
    exit 2
fi
here="$(cd "$(dirname "$0")" && pwd -P)"
lib="$(cd "$1" && pwd -P)"
out="$(mktemp -d "${TMPDIR:-/tmp}/swift-v22.XXXXXXXX")"
trap 'rm -rf -- "$out"' EXIT
for key in "${!THUNDER_SWIFT_@}" "${!GGML_CUDA_@}"; do unset "$key"; done
unset TOP1 STATS
export THUNDER_QWEN4_RESIDENT=1 THUNDER_MTP_REUSE_ACCEPTED=1 THUNDER_SWIFT_VOLTA=1
export GGML_CUDA_ROUTER_GRID=1 GGML_CUDA_SM70_MOE_DOWN=1 GGML_CUDA_VOLTA_GRAPH_REPLAY=1
export GGML_CUDA_SM70_QSA_VMAX=1
export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Mode 9 recomputes every candidate, so a byte comparison is meaningful.
export THUNDER_SWIFT_COARSE14=9
for name in pick14 pin14 pout14 prefill14 preq614 preq614short; do
    "${CXX:-c++}" -std=c++17 -O3 -UNDEBUG -I"$here/../../../ggml/include" "$here/bench$name.cpp" \
        -L"$lib" -Wl,-rpath-link,"$lib" -l:libggml-base.so.1 -l:libggml-cuda.so.1 -o "$out/check"
    THUNDER_SWIFT_VOLTA_V22=0 "$out/check" "$out/reference"
    THUNDER_SWIFT_FAST=1 "$out/check" "$out/result" 2>&1 | tee "$out/log"
    case "$name" in pick14) mark=coarse14 ;; preq614*) mark=preq614 ;; *) mark="$name" ;; esac
    grep -Fq "Swift $mark:" "$out/log" || { echo "Missing CUDA path $mark" >&2; exit 1; }
    test -s "$out/result"
    cmp "$out/reference" "$out/result"
    printf "%s  " "$name"
    sha256sum < "$out/result"
done
