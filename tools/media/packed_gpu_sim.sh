#!/usr/bin/env bash
# Checks the packed products and attention of src/media/packed_gpu.ail (Metal only) without a GPU: they run as C++ (packed_gpu_sim.cpp) in
# Apple's fragment layout against a double-precision reference. From the repository root. `asan` adds the address and
# undefined-behaviour sanitizers.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
flags=(-O2)
[ "${1:-}" = asan ] && flags=(-O1 -g -fsanitize=address,undefined)
# the kernels' text out of the AIL string, the Metal-only lines and address spaces out
for m in PK_PACK_MSL PK_MSL; do
    sed -n "/^$m := \"\"\"/,/^\"\"\"/p" src/media/packed_gpu.ail | sed -e '1d' -e '$d' -e 's/\\{/{/g' -e '/#include/d' \
        -e '/using namespace metal;/d' -e 's/_Pragma("clang loop unroll(full)")//' -e 's/<thread /</g' > "$out/$m.h"
done
# heads of 64 numbers with each shape of the attention, then heads of 16; the last three in the half-precision forms
for v in "64 1 4 0 0 0" "64 2 2 0 0 0" "64 2 4 0 0 0" "64 3 2 0 0 0" "64 3 4 0 0 0" "64 4 2 0 0 0" "16 2 4 0 0 0" "64 2 4 1 0 0" "64 2 4 0 1 0" "64 2 4 1 1 1"; do
    read -r d tr nb xh qh vh <<< "$v"
    g++ "${flags[@]}" -std=c++20 -Wno-attributes -fno-strict-aliasing -DPK_D="$d" -DPK_TR="$tr" -DPK_NB="$nb" -DPK_XH="$xh" -DPK_QH="$qh" \
        -DPK_VH="$vh" -I"$out" -Itools/media -o "$out/sim" tools/media/packed_gpu_sim.cpp
    echo -n "D $d TR $tr NB $nb XH $xh QH $qh VH $vh: "
    "$out/sim"
done
