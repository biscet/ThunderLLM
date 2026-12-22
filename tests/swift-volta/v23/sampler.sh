#!/usr/bin/env bash
# Host-only checked sampling tests against a shared build of this checkout.
set -euo pipefail
if [[ $# != 1 ]]; then
    echo "Usage: bash $0 build/bin" >&2
    exit 2
fi
here="$(cd "$(dirname "$0")" && pwd -P)"
root="$(cd "$here/../../.." && pwd -P)"
lib="$(cd "$1" && pwd -P)"
out="$(mktemp -d "${TMPDIR:-/tmp}/swift-sampler.XXXXXXXX")"
trap 'rm -rf -- "$out"' EXIT

# Keep the server helpers under test in sync with the implementation.
sed -n -e '/^struct swift17_round {$/,/^};$/p' \
       -e '/^static llama_tokens swift_checked_sample(/,/^}$/p' \
       "$root/tools/server/server-context.cpp" > "$out/sampler-server.inc"

"${CXX:-c++}" -std=c++17 -O2 -UNDEBUG -fvisibility=hidden -Wno-deprecated-declarations \
    -I"$out" -I"$root/common" -I"$root/ggml/include" -I"$root/include" -I"$root/vendor" -I"$root/src" \
    "$here/sampler.cpp" -L"$lib" -Wl,-rpath,"$lib" -lllama-common -lllama -lggml-base -o "$out/sampler"
"$out/sampler"
