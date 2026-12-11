#!/usr/bin/env bash
# Run from the repository root with one sm_70 CUDA device visible.
set -eu
lib=$(cd "${1:-build}/bin" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export LD_LIBRARY_PATH="$lib:${LD_LIBRARY_PATH:-}"
"${CXX:-c++}" -std=c++17 -O2 -Iggml/include tests/test-volta-router-grid.cpp \
    -L"$lib" -lggml -lggml-base -o "$tmp/check"
marker='CUDA router grid 256'
for enabled in 0 1; do
    GGML_CUDA_ROUTER_GRID="$enabled" "$tmp/check" "$tmp/out$enabled" >"$tmp/log$enabled" 2>&1 ||
        { cat "$tmp/log$enabled" >&2; exit 1; }
done
if grep -Fq "$marker" "$tmp/log0"; then
    echo 'Router grid ran in the reference process' >&2
    exit 1
fi
cat "$tmp/log1"
for n in 1 2 3 4; do
    grep -Fq "$marker: $n token(s)" "$tmp/log1" || { echo "Missing grid launch for $n" >&2; exit 1; }
done
cmp "$tmp/out0" "$tmp/out1"
echo 'Router logits, softmax and shared gate bitwise equal across 48 runs.'
