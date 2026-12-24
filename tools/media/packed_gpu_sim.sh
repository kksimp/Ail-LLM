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
# Heads of 64 numbers with each shape of the attention, heads of 16, the half-precision forms; then the products over windows.
pids=()
for v in "64 1 4 0 0 0" "64 2 2 0 0 0" "64 2 4 0 0 0" "64 3 2 0 0 0" "64 3 4 0 0 0" "64 4 2 0 0 0" "16 2 4 0 0 0" "64 2 4 1 0 0" "64 2 4 0 1 0" "64 2 4 1 1 1" \
    "win 4 4" "win 4 6" "win 2 6"; do
    (
        read -r d tr nb xh qh vh <<< "$v"
        how=(-DPK_D="$d" -DPK_TR="$tr" -DPK_NB="$nb" -DPK_XH="$xh" -DPK_QH="$qh" -DPK_VH="$vh")
        [ "$d" = win ] && how=(-DPK_WIN -DPK_NI="$tr" -DPK_NJ="$nb")
        exe="$out/sim${v// /_}"
        g++ "${flags[@]}" "${how[@]}" -std=c++20 -Wno-attributes -fno-strict-aliasing -I"$out" -Itools/media -o "$exe" tools/media/packed_gpu_sim.cpp
        r=$("$exe") || { echo "$v: FAIL $r"; exit 1; }
        echo "$v: $r"
    ) &
    pids+=($!)
    # as many at once as there are cores
    [ "$(jobs -rp | wc -l)" -ge "$(getconf _NPROCESSORS_ONLN)" ] && { wait "${pids[0]}"; pids=("${pids[@]:1}"); }
done
for p in "${pids[@]}"; do wait "$p"; done
