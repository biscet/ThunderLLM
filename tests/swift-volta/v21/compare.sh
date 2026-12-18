#!/usr/bin/env bash
# Compare the Swift v2.0 and v2.1 CUDA presets on one visible V100.
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: compare.sh REFERENCE_LIB_DIR CANDIDATE_LIB_DIR

Use v2.0 and v2.1 Linux build/bin directories or pass v2.1 build/bin
twice. The reference runs with THUNDER_SWIFT_VOLTA_V21=0. Both directories
must contain libggml-cuda.so.1. Set GGML_LIB_DIR if libggml-base.so.1 is
outside the candidate directory. Select one idle V100 with
CUDA_VISIBLE_DEVICES. The programs use visible device 0.

The suite runs 49 generated cases without model files or a server.
Allow 256 MiB in TMPDIR for the two largest output files and test programs.
Optional: CXX, GGML_INCLUDE_DIR, LD_LIBRARY_PATH, TMPDIR.
HELP
}

die() {
    printf 'Error: %s\n' "$*" >&2
    exit 1
}

if [[ ${1:-} == --help ]]; then usage; exit 0; fi
if [[ $# != 2 ]]; then usage >&2; exit 2; fi

[[ -n ${CUDA_VISIBLE_DEVICES:-} && $CUDA_VISIBLE_DEVICES != *,* ]] || die "Select one idle V100 with CUDA_VISIBLE_DEVICES"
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
out="$(mktemp -d "${TMPDIR:-/tmp}/swift-volta-v21.XXXXXXXX")"
printf 'Test logs: %s\n' "$out"
mkdir "$out/bin"
trap 'rm -rf -- "$out/bin"' EXIT

# Keep the non-Swift options in sync with profiles/swift-512k.json.
for key in "${!THUNDER_SWIFT_@}" "${!GGML_CUDA_@}"; do
    unset "$key"
done
export THUNDER_QWEN4_RESIDENT=1 THUNDER_MTP_REUSE_ACCEPTED=1 THUNDER_SWIFT_VOLTA=1 THUNDER_SWIFT_VOLTA_V22=0
export GGML_CUDA_ROUTER_GRID=1 GGML_CUDA_SM70_MOE_DOWN=1 GGML_CUDA_VOLTA_GRAPH_REPLAY=1
export GGML_CUDA_SM70_QSA_VMAX=1

run_test() (
    local variant="$1" dir="$2" log="$out/$prog.$1.log" lib
    local args=("$out/$variant.bin")
    export LD_LIBRARY_PATH="$dir:$common${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    if [[ $variant == reference ]]; then
        export THUNDER_SWIFT_VOLTA_V21=0
    elif [[ $variant == fallback ]]; then
        export THUNDER_SWIFT_COMBINE13=0
    fi
    if [[ $prog == benchinputs12 ]]; then
        # The synchronous control must bypass the hook even when both builds export it.
        if [[ $variant == reference ]]; then args+=(synchronous); else args+=(batched); fi
    elif [[ -n $mode ]]; then
        args+=("$mode")
    fi

    # Check the resolved backend. Merely changing LD_LIBRARY_PATH is insufficient for some builds.
    lib="$(ldd "$exe" | sed -n 's/^[[:space:]]*libggml-cuda\.so\.1 => \(.*\) (0x.*$/\1/p')"
    [[ $lib -ef "$dir/libggml-cuda.so.1" ]] || die "$prog: unexpected $variant CUDA library: $lib"
    "$exe" "${args[@]}" >"$log" 2>&1 || { cat "$log" >&2; die "$prog: $variant failed"; }
    [[ $(wc -c <"$out/$variant.bin") -eq $bytes ]] || die "$prog: expected $bytes bytes from $variant"
)

passed=0
total=0
while read -r prog bytes unit mode; do
    unit="${unit:-$prog}"
    exe="$out/bin/$unit"
    if [[ ! -x $exe ]]; then
        source_file="$here/$unit.cpp"
        if [[ ! -f $source_file ]]; then source_file="$here/../v2/$unit.cpp"; fi
        if [[ ! -f $source_file ]]; then source_file="$here/../$unit.cpp"; fi
        "${CXX:-c++}" -std=c++17 -O3 -UNDEBUG -I"$include" "$source_file" \
            -L"$new" -L"$common" -Wl,-rpath-link,"$common" \
            -l:libggml-base.so.1 -l:libggml-cuda.so.1 -o "$exe"
    fi
    run_test reference "$ref"
    run_test candidate "$new"
    cmp "$out/reference.bin" "$out/candidate.bin" || die "$prog: output mismatch"
    digest="$(sha256sum <"$out/candidate.bin")"
    printf '%-18s %9d bytes  %s\n' "$prog" "$bytes" "${digest%% *}"
    rm -f -- "$out/candidate.bin"
    if [[ $prog == benchpair11 ]]; then
        run_test fallback "$new"
        cmp "$out/reference.bin" "$out/fallback.bin" || die "$prog: shared expert fallback mismatch"
        grep -Fq 'Swift combine13:' "$out/$prog.candidate.log" || die "$prog: combined path missing"
        grep -Fq 'Swift joint12:' "$out/$prog.fallback.log" || die "$prog: joint fallback missing"
        if grep -Fq 'Swift combine13:' "$out/$prog.fallback.log"; then
            die "$prog: combined path active with COMBINE13 disabled"
        fi
        rm -f -- "$out/fallback.bin"
    fi
    rm -f -- "$out/reference.bin"
    passed=$((passed + 1))
    total=$((total + bytes))
done <<'CASES'
benchattn11 9064448
benchattn13 22020096 attention-output 4
benchchain13 25896960
benchcommit10 23275520
benchconv8 32768000
benchdraft12 645120 q5 draft
bencheh13 3440640
benchend12 23685120 moe independent
benchfinal13 16941568 final-hc alias
benchgaps12 73728000 qsa gaps
benchgate10 19519488
benchgate11 11796480
benchgdn11 33930240
benchgrid10 2621440
benchhc8 15485184
benchhc9 21876480
benchhead12 22282880
benchindex11 425984
benchinputs12 7680
benchmid13 4669440 qsa mid
benchmm10 4195328
benchmm5 1118208
benchmm8 1572864
benchmm9 10281600
benchmoe10 6003520
benchmtp13 23301120 mtp 1
benchmtp4 93204480 mtp 4
benchops6 6691920
benchoutmtp13 5505024 attention-output 1
benchpair11 4687680
benchple9 14745600
benchpre8 4587520
benchpreattn12 16599040 attention-input 4
benchpremtp13 4149760 attention-input 1
benchqknorm8 19660800
benchqkv13 921600 q5 qkv
benchqsa10 14991360
benchreal13 3407872 final-hc reuse
benchrepeat 39475200 moe repeat
benchrouter9 1029120
benchrs8 22620160
benchsort12 58248
benchsparse12 3440640 qsa sparse
benchstage13 15607680 mixers stage
benchtail10 4194304
benchwindow13plus 34891776
benchwindow9 17160192
cold 4977600 mixers cold
stress 36502400 mixers stress
CASES

[[ $passed == 49 && $total == 779663384 ]] || die "Incomplete suite: $passed cases and $total bytes"

# Ensure the reference used the v2.0 preset and the candidate exercised the new paths.
for tag in 'HCN11=2' 'HCU11=4' 'GDN11=2' 'PACK11=2' 'PAIR11=4' \
        'Swift gate11: SM70 SwiGLU mode 6' 'Swift rows11: SM70 expert down mode 5' \
        'Swift pair11: shared expert tail' 'Swift index11:' \
        'Swift attn11: K rotation' 'Swift attn11: output rotation'; do
    grep -Fq -- "$tag" "$out"/*.reference.log || die "Missing reference activation: $tag"
done

# KVIN13 runs in llama-context and requires a separate MTP server check.
for tag in 'THUNDER_SWIFT_GDN12=1:' 'THUNDER_SWIFT_HC12=1:' 'THUNDER_SWIFT_HCU12=1:' \
        'THUNDER_SWIFT_HEAD12=1: SM70 Q8 output head M=1' 'THUNDER_SWIFT_HEAD12=1: SM70 Q8 output head M=4' \
        'THUNDER_SWIFT_PREATTN12=1:' 'THUNDER_SWIFT_QSA12=1:' \
        'Swift gate12: SM70 SwiGLU type 12' 'Swift gate12: SM70 SwiGLU type 13' \
        'Swift gate12: SM70 SwiGLU type 23' 'Swift rows12: SM70 expert down' \
        'Swift end12:' 'Swift inputs12:' 'Swift mm12:' 'Swift Q512:' 'Swift sort12:' \
        'THUNDER_SWIFT_LASTHC13: final HC post' 'THUNDER_SWIFT_LASTHC13: Q5_K final HC' \
        'THUNDER_SWIFT_MTPHC13=7:' 'THUNDER_SWIFT_STAGE13=3:' \
        'Swift attn13:' 'Swift combine13:' 'Swift eh13:' 'Swift mid13:' 'Swift outmtp13:' \
        'Swift pack13:' 'Swift premtp13:' 'Swift window13:'; do
    grep -Fq -- "$tag" "$out"/*.candidate.log || die "Missing candidate activation: $tag"
    if grep -Fq -- "$tag" "$out"/*.reference.log; then
        die "Unexpected reference activation: $tag"
    fi
done
printf 'All %d CUDA comparisons passed (%d bytes per preset). Logs: %s\n' "$passed" "$total" "$out"
