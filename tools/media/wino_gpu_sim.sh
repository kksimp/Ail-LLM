#!/usr/bin/env bash
# Checks the SIMD-group product of src/media/wino_simd.ail (`esrgan --gpu` and `flux --gpu` on Metal, AIL_WINO_MUL) without a
# GPU: it runs as C++ (wino_gpu_sim.cpp) in Apple's fragment layout against a double-precision reference. From the repository
# root. `asan` adds the address and undefined-behaviour sanitizers.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
flags=(-O2)
[ "${1:-}" = asan ] && flags=(-O1 -g -fsanitize=address,undefined)
# the kernel's text out of the AIL string, the Metal-only lines and address spaces out, the tiles as static arrays
sed -n '/^WN_MSL := """/,/^"""/p' src/media/wino_simd.ail | sed -e '1d' -e '$d' -e 's/\\{/{/g' -e 's/\\\\/\\/g' \
    -e '/#include/d' -e '/using namespace metal;/d' -e 's/_Pragma("clang loop unroll(full)")//' -e 's/<thread /</g' \
    -e 's/^ *threadgroup WN_T \([a-z]*\)\[/alignas(16) static WN_T \1[/' > "$out/kernels.h"
[ "$(grep -c '^alignas(16) static' "$out/kernels.h")" = 2 ]
# BM BN BK WM F PF T
run() {
    g++ "${flags[@]}" -std=c++20 -Wno-attributes -DWN_BM=$1 -DWN_BN=$2 -DWN_BK=$3 -DWN_WM=$4 -DWN_F=$5 -DWN_PF=$6 -DWN_T=$7 -DWN_T4=${7}4 \
        -I"$out" -Itools/media -o "$out/sim$1$2$3$4$5$6$7" tools/media/wino_gpu_sim.cpp
    "$out/sim$1$2$3$4$5$6$7"
}
pids=()
for cfg in "64 64 16 2 0 0 half" "64 32 16 2 0 0 half" "64 32 32 2 0 1 half" "32 64 32 1 0 0 half" "64 64 32 2 0 0 half" "32 32 16 2 1 0 half" "64 32 16 2 1 1 float"; do
    run $cfg &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
