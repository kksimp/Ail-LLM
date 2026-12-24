#!/usr/bin/env bash
# Checks the packed products of src/media/packed_gpu.ail (Metal only) without a GPU: they run as C++ (packed_gpu_sim.cpp) in
# Apple's fragment layout against a double-precision reference. From the repository root. `asan` adds the address and
# undefined-behaviour sanitizers.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
flags=(-O2)
[ "${1:-}" = asan ] && flags=(-O1 -g -fsanitize=address,undefined)
# the kernels' text out of the AIL string, the Metal-only lines and address spaces out
sed -n '/^PK_MSL := """/,/^"""/p' src/media/packed_gpu.ail | sed -e '1d' -e '$d' -e 's/\\{/{/g' -e '/#include/d' \
    -e '/using namespace metal;/d' -e 's/_Pragma("clang loop unroll(full)")//' -e 's/<thread /</g' > "$out/kernels.h"
for how in "" "-DPK_WIN -DPK_NI=4 -DPK_NJ=4" "-DPK_WIN -DPK_NI=4 -DPK_NJ=6" "-DPK_WIN -DPK_NI=2 -DPK_NJ=6"; do
    # shellcheck disable=SC2086
    g++ "${flags[@]}" $how -std=c++20 -Wno-attributes -fno-strict-aliasing -I"$out" -Itools/media -o "$out/sim" tools/media/packed_gpu_sim.cpp
    "$out/sim"
done
