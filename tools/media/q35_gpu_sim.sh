#!/usr/bin/env bash
# Checks the SIMD-group kernels of a prompt's pass of `--gpu-token q35` (src/llm/gq35.ail, gq35_pass.ail; Metal only)
# without a GPU: they run as C++ (q35_gpu_sim.cpp) in Apple's fragment layout against a double-precision reference. From
# the repository root. `asan` adds the address and undefined-behaviour sanitizers.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
flags=(-O2)
[ "${1:-}" = asan ] && flags=(-O1 -g -fsanitize=address,undefined)
# a kernel source out of its AIL string, the Metal-only lines and address spaces out, the tiles as static arrays
msl() {
    sed -n "/^$1 := \"\"\"/,/^\"\"\"/p" "$2" | sed -e '1d' -e '$d' -e 's/\\{/{/g' -e 's/\\\\/\\/g' \
        -e '/#include/d' -e '/using namespace metal;/d' -e 's/_Pragma("clang loop unroll(full)")//' -e 's/<thread /</g' \
        -e 's/^ *threadgroup \(half\|float\) \([a-z]*\)\[/alignas(16) static \1 \2[/'
}
{ msl Q35_SIMD_MSL src/llm/gq35.ail; msl Q35_FL_MSL src/llm/gq35_pass.ail; msl Q35_PRE_MSL src/llm/gq35_pass.ail; } > "$out/kernels.h"
for hd in 256 128; do
    g++ "${flags[@]}" -std=c++20 -Wno-attributes -DFL_D=$hd -I"$out" -Itools/media -o "$out/sim" tools/media/q35_gpu_sim.cpp
    "$out/sim"
done
