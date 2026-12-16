#!/usr/bin/env bash
# Compare the v10 and v11 kernel selections on one visible V100.
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: compare.sh REFERENCE_LIB_DIR CANDIDATE_LIB_DIR

Pass two ABI-compatible Linux library directories or the same build/bin
twice. Both must contain libggml-cuda.so.1. Set GGML_LIB_DIR if the shared
libggml-base.so.1 is outside the candidate directory. Select one idle V100
with CUDA_VISIBLE_DEVICES. The programs use visible device 0.

Optional: CXX, GGML_INCLUDE_DIR, LD_LIBRARY_PATH, TMPDIR.
HELP
}

die() {
    printf 'Error: %s\n' "$*" >&2
    exit 1
}

if [[ ${1:-} == --help ]]; then usage; exit 0; fi
if [[ $# != 2 ]]; then usage >&2; exit 2; fi

here="$(cd "$(dirname "$0")" && pwd -P)"
include="${GGML_INCLUDE_DIR:-$here/../../../ggml/include}"
ref="$(cd "$1" && pwd -P)"
new="$(cd "$2" && pwd -P)"
common="$(cd "${GGML_LIB_DIR:-$new}" && pwd -P)"
[[ -r "$include/ggml-cuda.h" ]] || die "Missing GGML headers in $include"
for dir in "$ref" "$new"; do
    [[ -r "$dir/libggml-cuda.so.1" ]] || die "Missing libggml-cuda.so.1 in $dir"
done
[[ -r "$common/libggml-base.so.1" ]] || die "Missing libggml-base.so.1 in $common"
for tool in "${CXX:-c++}" cmp ldd sha256sum; do
    command -v "$tool" >/dev/null || die "Missing tool: $tool"
done

ulimit -c 0
umask 077
out="$(mktemp -d "${TMPDIR:-/tmp}/swift-volta-v2.XXXXXXXX")"
printf 'Test logs: %s\n' "$out"
trap 'rm -f -- "$out/test"' EXIT

# Pin the shared settings explicitly so neither preset nor inherited switches affect the reference.
unset THUNDER_SWIFT_VOLTA THUNDER_SWIFT_VOLTA_V2
for key in ${!THUNDER_SWIFT_@}; do
    unset "$key"
done
export GGML_CUDA_ROUTER_GRID=1 GGML_CUDA_SM70_MOE_DOWN=1 GGML_CUDA_VOLTA_GRAPH_REPLAY=1
export GGML_CUDA_SM70_QSA_VMAX=1 GGML_CUDA_SM70_DOWN_HALF_Q8=1
export THUNDER_SWIFT_CONCAT=1 THUNDER_SWIFT_DOWN6=16 THUNDER_SWIFT_DOWN7=1 THUNDER_SWIFT_FUSE4=3
export THUNDER_SWIFT_GATE6=16 THUNDER_SWIFT_GDN6=1 THUNDER_SWIFT_HC4=1 THUNDER_SWIFT_HC7=7
export THUNDER_SWIFT_HCN6=1 THUNDER_SWIFT_KV6=1 THUNDER_SWIFT_MM5=1 THUNDER_SWIFT_MM6=5
export THUNDER_SWIFT_PLE5=1 THUNDER_SWIFT_Q8_MODE=3 THUNDER_SWIFT_SMALL4=1 THUNDER_SWIFT_SMALL7=1
export THUNDER_SWIFT_SNAP5=1 THUNDER_SWIFT_SORT=1 THUNDER_SWIFT_TOP1=1 THUNDER_SWIFT_TOP6=1
export THUNDER_SWIFT_UP4=1 THUNDER_SWIFT_VRAM5=1 THUNDER_SWIFT_HEAD_Q8=1
export THUNDER_SWIFT_RS8=1 THUNDER_SWIFT_REPLAY8=1 THUNDER_SWIFT_CONV8=3 THUNDER_SWIFT_QKNORM8=1 THUNDER_SWIFT_PRE8=3
export THUNDER_SWIFT_WINDOW9=2 THUNDER_SWIFT_PLE9=1 THUNDER_SWIFT_ROUTER9=2 THUNDER_SWIFT_GRID9=1
export THUNDER_SWIFT_HC9=1 THUNDER_SWIFT_UP9=2 THUNDER_SWIFT_DRAFT9=1
export THUNDER_SWIFT_HC10=3 THUNDER_SWIFT_HCD10=5 THUNDER_SWIFT_MOE10=1
export THUNDER_SWIFT_MM10=5 THUNDER_SWIFT_TAIL10=1 THUNDER_SWIFT_DOWN10=1 THUNDER_SWIFT_GATE10=1
export THUNDER_SWIFT_QSA10=4 THUNDER_SWIFT_GRID10=2 THUNDER_SWIFT_COMMIT10=1

run_test() (
    local variant="$1" dir="$2" log="$out/$prog.$1.log" lib
    export LD_LIBRARY_PATH="$dir:$common${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    if [[ $variant != reference ]]; then
        export THUNDER_SWIFT_HCU11=4 THUNDER_SWIFT_HCN11=2 THUNDER_SWIFT_GDN11=2 THUNDER_SWIFT_GATE11=6
        export THUNDER_SWIFT_PAIR11=1 THUNDER_SWIFT_PACK11=2 THUNDER_SWIFT_INDEX11=1
        export THUNDER_SWIFT_ROWS11=5 THUNDER_SWIFT_ATTN11=3
    fi
    if [[ $variant == grid_off ]]; then
        export THUNDER_SWIFT_GRID9=0
    fi
    # A missing or mismatched SONAME can silently select a backend from another build.
    lib="$(ldd "$out/test" | sed -n 's/^[[:space:]]*libggml-cuda\.so\.1 => \(.*\) (0x.*$/\1/p')"
    [[ $lib -ef "$dir/libggml-cuda.so.1" ]] || die "$prog: unexpected $variant CUDA library: $lib"
    "$out/test" "$out/$variant.bin" >"$log" 2>&1 || { cat "$log" >&2; die "$prog: $variant failed"; }
    [[ $(wc -c <"$out/$variant.bin") -eq $bytes ]] || die "$prog: expected $bytes bytes from $variant"
)

passed=0
while read -r prog bytes; do
    source_file="$here/$prog.cpp"
    if [[ $prog == benchops6 ]]; then source_file="$here/../benchops6.cpp"; fi
    "${CXX:-c++}" -std=c++17 -O3 -UNDEBUG -I"$include" "$source_file" \
        -L"$new" -L"$common" -Wl,-rpath-link,"$common" \
        -l:libggml-base.so.1 -l:libggml-cuda.so.1 -o "$out/test"
    run_test reference "$ref"
    run_test candidate "$new"
    cmp "$out/reference.bin" "$out/candidate.bin" || die "$prog: output mismatch"
    if [[ $prog == benchpair11 ]]; then
        run_test grid_off "$new"
        cmp "$out/reference.bin" "$out/grid_off.bin" || die "$prog: output mismatch with GRID9 disabled"
        if grep -Fq 'packed projection active' "$out/$prog.grid_off.log"; then
            die "$prog: packing was active with GRID9 disabled"
        fi
        rm -f -- "$out/grid_off.bin"
    fi
    digest="$(sha256sum <"$out/candidate.bin")"
    printf '%-16s %9d bytes  %s\n' "$prog" "$bytes" "${digest%% *}"
    rm -f -- "$out/reference.bin" "$out/candidate.bin"
    passed=$((passed + 1))
done <<'CASES'
benchattn11 9064448
benchcommit10 23275520
benchconv8 32768000
benchgate10 19519488
benchgate11 11796480
benchgdn11 33930240
benchgrid10 2621440
benchhc8 15485184
benchhc9 21876480
benchindex11 425984
benchmm10 4195328
benchmm9 10281600
benchmoe10 6003520
benchops6 6691920
benchpair11 4687680
benchple9 14745600
benchpre8 4587520
benchqknorm8 19660800
benchqsa10 14991360
benchrouter9 1029120
benchrs8 22620160
benchtail10 4194304
benchwindow9 17160192
CASES

[[ $passed == 23 ]] || die "Incomplete suite: $passed tests"
# PACK11=2 selects joint projection mode 4 internally.
for tag in 'HCN11=2' 'HCU11=4' 'GDN11=2' 'PACK11=2' 'PAIR11=4' \
        'Swift gate11: SM70 SwiGLU mode 6' 'Swift rows11: SM70 expert down mode 5' \
        'Swift pair11: shared expert tail' 'Swift index11:' \
        'Swift attn11: K rotation' 'Swift attn11: output rotation'; do
    grep -Fq "$tag" "$out"/*.candidate.log || die "Missing candidate activation: $tag"
    if grep -Fq "$tag" "$out"/*.reference.log; then
        die "Unexpected reference activation: $tag"
    fi
done
printf 'All %d GPU comparisons passed. Logs: %s\n' "$passed" "$out"
