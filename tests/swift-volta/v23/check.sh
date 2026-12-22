#!/usr/bin/env bash
# Requires a shared GGML build. The optional CUDA run needs an idle SM70 device.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 || ( ${2:-} != "" && ${2:-} != --cuda ) ]]; then
    echo "Usage: bash $0 build/bin [--cuda]" >&2
    exit 2
fi
here="$(cd "$(dirname "$0")" && pwd -P)"
root="$(cd "$here/../../.." && pwd -P)"
lib="$(cd "$1" && pwd -P)"
out="$(mktemp -d "${TMPDIR:-/tmp}/swift-v23.XXXXXXXX")"
trap 'rm -rf -- "$out"' EXIT
cxx=("${CXX:-c++}" -std=c++17 -O1 -UNDEBUG -I"$root/ggml/include")
drop=(-Wl,--gc-sections)
if [[ $(uname -s) == Darwin ]]; then
    drop=(-Wl,-dead_strip)
fi
"${cxx[@]}" -I"$root/include" -I"$root/common" -I"$root/vendor" -Wno-deprecated-declarations \
    -ffunction-sections -fdata-sections -fvisibility=hidden "${drop[@]}" "$here/lookup15.cpp" -o "$out/lookup"
"$out/lookup"
ggml=(-L"$lib" -Wl,-rpath,"$lib" -lggml-base)
"${cxx[@]}" "$here/compact16.cpp" "${ggml[@]}" -lggml-cpu -o "$out/cpu"
"$out/cpu"
if [[ ${2:-} == --cuda ]]; then
    : "${CUDA_VISIBLE_DEVICES:?Select an idle SM70 GPU}"
    "${cxx[@]}" -DSWIFT_TEST_CUDA "$here/compact16.cpp" "${ggml[@]}" -lggml-cuda -o "$out/cuda"
    export THUNDER_SWIFT_VOLTA=1 THUNDER_SWIFT_TOP1=1 THUNDER_SWIFT_COMPACT16=1
    unset THUNDER_SWIFT_VOLTA_V2 THUNDER_SWIFT_VOLTA_V21 THUNDER_SWIFT_VOLTA_V22
    "$out/cuda" 2>&1 | tee "$out/log"
    grep -Fq 'Swift compact16: two-pass SM70 top-1 active' "$out/log"
fi
