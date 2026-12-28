#!/usr/bin/env bash
# Run with both GPUs idle, RTX 3060 first, V100 second. Optionally pass the
# IQ3 target shards and the MTP file after the build directory.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
build="$(cd "${1:-$root/build}" && pwd)"
if (( $# )); then shift; fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export LD_LIBRARY_PATH="$build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
out="$(mktemp -d "${TMPDIR:-/tmp}/mistral-nano.XXXXXXXX")"
trap 'rm -rf -- "$out"' EXIT
ulimit -c 0
for name in logits range iq3 q8 decode rows activation conv reduction router qknorm pack gather; do
    "${CXX:-c++}" -std=c++17 -O3 -I"$root/ggml/include" "$here/check-$name.cpp" \
        -L"$build/bin" -lggml -lggml-base -o "$out/check-$name"
done
export THUNDER_NEMO_MTP2=1
for logits in 0 1; do
    THUNDER_NEMO_LOGITS="$logits" "$out/check-logits" CUDA1
    THUNDER_NEMO_Q8_MULTI=0 THUNDER_NEMO_Q8_FIXED=0 THUNDER_NEMO_Q8="$logits" "$out/check-q8" > "$out/q8-$logits.bin"
done
cmp "$out/q8-0.bin" "$out/q8-1.bin"
THUNDER_NEMO_Q8_MULTI=1 THUNDER_NEMO_Q8_FIXED=1 THUNDER_NEMO_Q8=1 "$out/check-q8" > "$out/q8-fixed.bin" 2> "$out/q8-fixed.log" || {
    cat "$out/q8-fixed.log" >&2
    exit 1
}
for shape in "3072 N=4096" "4096 N=3072" "3072 N=262144"; do
    grep -F "SM70 fixed Q8 K=$shape" "$out/q8-fixed.log"
done
grep -F 'SM70 fixed Q8 GDP projections' "$out/q8-fixed.log"
cmp "$out/q8-1.bin" "$out/q8-fixed.bin"
echo "PASS CUDA1 Q8 one-, two- and three-row projections"
for gpu in CUDA0 CUDA1; do
    for mode in 0 1; do
        THUNDER_NEMO_PAD="$mode" THUNDER_NEMO_NORM="$mode" THUNDER_NEMO_ACT="$mode" \
        THUNDER_NEMO_MV_GROUP="$mode" THUNDER_NEMO_GROUP_Q8="$mode" THUNDER_NEMO_GATES="$mode" THUNDER_NEMO_GATE_F32="$mode" \
            "$out/check-decode" "$gpu" >"$out/decode-$mode.bin" 2>"$out/decode-$mode.log" || {
                cat "$out/decode-$mode.log" >&2
                exit 1
            }
    done
    grep -F 'combined beta and alpha Q8 projections' "$out/decode-1.log"
    grep -F 'combined residual read and normalization' "$out/decode-1.log"
    if [[ "$gpu" == CUDA0 ]]; then
        grep -F 'single launch for four Q8 GDP projections on SM86' "$out/decode-1.log"
        grep -F 'shared Q8_1 input for four GDP' "$out/decode-1.log"
    else
        grep -F 'F32 router projection on SM70' "$out/decode-1.log"
    fi
    cmp "$out/decode-0.bin" "$out/decode-1.bin"
    echo "PASS $gpu Nano decode fusions"
    for name in conv reduction router qknorm pack gather; do
        for mode in 0 1; do
            THUNDER_NEMO_QK_PACK="$mode" THUNDER_NEMO_PAD="$mode" THUNDER_NEMO_INDEX_GATHER="$mode" \
            THUNDER_NEMO_ROUTER_LOOP="$mode" \
            THUNDER_NEMO_QKNORM="$mode" THUNDER_NEMO_CONV="$mode" THUNDER_NEMO_REDUCE="$mode" THUNDER_NEMO_ROUTER="$mode" \
                "$out/check-$name" "$gpu" >"$out/$name-$mode.bin" 2>"$out/$name-$mode.log" || {
                    cat "$out/$name-$mode.log" >&2
                    exit 1
                }
        done
        cmp "$out/$name-0.bin" "$out/$name-1.bin"
        echo "PASS $gpu $name"
    done
    grep -F 'combined GDP Q/K normalization, gates and padding' "$out/pack-1.log"
    grep -F 'Q8_0 KV gather mode 1' "$out/gather-1.log"
    if [[ "$gpu" == CUDA1 ]]; then
        grep -F 'compact router loop on SM70' "$out/router-1.log"
    fi
    grep -F 'combined GDP query and key normalization' "$out/qknorm-1.log"
    grep -F 'convolution with SiLU' "$out/conv-1.log"
    grep -F 'ten-expert weighted reduction' "$out/reduction-1.log"
    grep -F 'parallel 512-expert sigmoid router' "$out/router-1.log"
    for mode in 0 1; do
        THUNDER_NEMO_ROWS="$mode" "$out/check-rows" "$gpu" >"$out/rows-$mode.bin" 2>"$out/rows-$mode.log" || {
            cat "$out/rows-$mode.log" >&2
            exit 1
        }
        GGML_CUDA_NANO_IQ3=6 THUNDER_NEMO_ACT=1 THUNDER_NEMO_ACT_Q8="$mode" \
            "$out/check-activation" "$gpu" "$@" >"$out/act-$mode.bin" 2>"$out/act-$mode.log" || {
                cat "$out/act-$mode.log" >&2
                exit 1
            }
    done
    grep -F 'combined GDN pending' "$out/rows-1.log"
    grep -F 'combined routed activation' "$out/act-1.log"
    cmp "$out/rows-0.bin" "$out/rows-1.bin"
    cmp "$out/act-0.bin" "$out/act-1.bin"
    echo "PASS $gpu pending state rows and Q8 activation packing"
    for tile in 0 1 2 3; do
        THUNDER_NEMO_INDEX_TILE="$tile" THUNDER_NEMO_INDEX_TOPK=1 \
            THUNDER_NEMO_INDEX_DECODE=$((tile / 2)) THUNDER_NEMO_INDEX_PAIR=$((tile % 2)) THUNDER_NEMO_TOPK_DECODE=$((tile % 2)) \
            THUNDER_NEMO_INDEX_FAST=$((tile / 2)) THUNDER_NEMO_INDEX_STRIDE=$((tile / 3)) "$out/check-range" "$gpu"
    done
    if (( $# )); then
        for mode in 0 1 2 5 6; do
            THUNDER_NEMO_IQ3_LOAD=0 GGML_CUDA_NANO_IQ3="$mode" "$out/check-iq3" "$gpu" 40 "$@" >"$out/$mode.bin"
            if (( mode )); then cmp "$out/0.bin" "$out/$mode.bin"; fi
        done
        THUNDER_NEMO_IQ3_LOAD=1 GGML_CUDA_NANO_IQ3=6 "$out/check-iq3" "$gpu" 40 "$@" \
            >"$out/aligned.bin" 2>"$out/aligned.log" || { cat "$out/aligned.log" >&2; exit 1; }
        grep -F 'aligned IQ3_XXS index loads' "$out/aligned.log"
        cmp "$out/6.bin" "$out/aligned.bin"
        echo "PASS $gpu IQ3 expert projections"
    fi
done
