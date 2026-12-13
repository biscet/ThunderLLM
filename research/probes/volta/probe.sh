#!/usr/bin/env bash
# Run with only the intended SM70 device visible.
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?Please select the test GPU}"
src=${1:?Pass ThunderLLM source directory}
build=${2:?Pass CUDA build directory}
result=${3:?Pass an empty output directory}
mkdir -p "$result"
probe=$result/probe
export LD_LIBRARY_PATH="$build/bin:${LD_LIBRARY_PATH:-}"
c++ -std=c++17 -O2 -Wall -Wextra -I"$src/ggml/include" "$(dirname "$0")/probe.cpp" -L"$build/bin" -lggml-cuda -lggml-base -o "$probe"
unset GGML_CUDA_SM70_MOE_DOWN GGML_CUDA_SM70_QSA_VMAX
run_probe() {
    local op=$1 toggle=$2 message=$3
    "$probe" "$op" "$result/$op-ref.bin" > "$result/$op-ref.txt" 2> "$result/$op-ref.log"
    env "$toggle=1" "$probe" "$op" "$result/$op-new.bin" > "$result/$op-new.txt" 2> "$result/$op-new.log"
    grep -F "$message" "$result/$op-new.log"
    paste "$result/$op-ref.txt" "$result/$op-new.txt"
    cmp "$result/$op-ref.bin" "$result/$op-new.bin"
    sha256sum "$result/$op-"*.bin
}
run_probe qsa GGML_CUDA_SM70_QSA_VMAX 'SM70 QSA HMMA warp V max active'
run_probe moe GGML_CUDA_SM70_MOE_DOWN 'SM70 MoE fused top-8 down active'
