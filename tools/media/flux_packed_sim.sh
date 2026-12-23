#!/usr/bin/env bash
# Checks the packed 4-bit products of src/media/flux_packed.ail (Metal only) without a GPU: they run as C++
# (flux_packed_sim.cpp) in Apple's fragment layout against a double-precision reference. From the repository root. `asan`
# adds the address and undefined-behaviour sanitizers.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
flags=(-O2)
[ "${1:-}" = asan ] && flags=(-O1 -g -fsanitize=address,undefined)
# the kernels' text out of the AIL string, the Metal-only lines and address spaces out
sed -n '/^FLUX_PACKED_MSL := """/,/^"""/p' src/media/flux_packed.ail | sed -e '1d' -e '$d' -e 's/\\{/{/g' -e '/#include/d' \
    -e '/using namespace metal;/d' -e 's/_Pragma("clang loop unroll(full)")//' -e 's/<thread /</g' > "$out/kernels.h"
for h in 0 1; do
    g++ -DFK_HALF=$h "${flags[@]}" -std=c++20 -Wno-attributes -fno-strict-aliasing -I"$out" -Itools/media -o "$out/sim" tools/media/flux_packed_sim.cpp
    "$out/sim"
done
