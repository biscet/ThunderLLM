#!/usr/bin/env bash
# Run with one idle V100 selected by CUDA_VISIBLE_DEVICES.
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?Select the test V100}"
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
build="${1:-$root/build}"
export LD_LIBRARY_PATH="$build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
out="$(mktemp -d "${TMPDIR:-/tmp}/swift-volta.XXXXXXXX")"
trap 'rm -rf -- "$out"' EXIT
ulimit -c 0
for key in ${!THUNDER_SWIFT_@}; do
    unset "$key"
done
export GGML_CUDA_VOLTA_GRAPH_REPLAY=1 GGML_CUDA_SM70_MOE_DOWN=1 GGML_CUDA_SM70_DOWN_HALF_Q8=1
export THUNDER_SWIFT_VOLTA=1 THUNDER_SWIFT_VOLTA_V2=0

# Hold earlier optimizations constant and compare the three new kernels
# against their original paths in the same build.
for prog in benchhc7 benchsmall7 benchmoe6 benchops6 benchmm5 benchhc4; do
    "${CXX:-c++}" -std=c++17 -O3 -UNDEBUG -I"$root/ggml/include" "$here/$prog.cpp" \
        -L"$build/bin" -lggml-base -lggml-cuda -o "$out/$prog"
    args=()
    if [[ "$prog" == benchhc4 ]]; then args+=(f16); fi
    THUNDER_SWIFT_HC7=0 THUNDER_SWIFT_DOWN7=0 THUNDER_SWIFT_SMALL7=0 \
        "$out/$prog" "$out/base.bin" "${args[@]}" >"$out/base.log" 2>&1 || { cat "$out/base.log"; exit 1; }
    "$out/$prog" "$out/new.bin" "${args[@]}" >"$out/new.log" 2>&1 || { cat "$out/new.log"; exit 1; }
    test -s "$out/new.bin"
    cmp "$out/base.bin" "$out/new.bin"
    case "$prog" in
        benchhc7) grep -q 'Swift HC7: down' "$out/new.log" && grep -q 'Swift HC7: post' "$out/new.log" || exit 1 ;;
        benchmoe6) grep -q 'MoE down7 mode 1' "$out/new.log" ;;
        benchsmall7) grep -q 'THUNDER_SWIFT_SMALL7=1 active' "$out/new.log" ;;
    esac
    echo "$prog passed"
done
