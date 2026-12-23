#!/usr/bin/env bash
# Checks the SIMD-group kernels of src/media/demucs_gpu_simd.ail (`ail-llm demucs --gpu` and `fa-serve --gpu` on Metal) without a GPU: the
# kernels run as C++ (demucs_gpu_sim.cpp) in Apple's fragment layout against a double-precision reference, for every
# tile and option demucs_gpu.ail asks for and every shape of product the networks have. From the repository root.
# `asan` adds the address and undefined-behaviour sanitizers (an out-of-range read fails; about 10x slower).
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
flags=(-O2)
[ "${1:-}" = asan ] && flags=(-O1 -g -fsanitize=address,undefined)
# the kernels' text out of the AIL string, the Metal-only lines and address spaces out, the tiles as static arrays
sed -n '/^DMG_SIMD_MSL := """/,/^"""/p' src/media/demucs_gpu_simd.ail | sed -e '1d' -e '$d' -e 's/\\{/{/g' -e 's/\\\\/\\/g' \
    -e '/#include/d' -e '/using namespace metal;/d' -e 's/_Pragma("clang loop unroll(full)")//' -e 's/<thread /</g' \
    -e 's/^ *threadgroup \(DM_XT\|DM_WT\|float\) \([a-z]*\)\[/alignas(16) static \1 \2[/' > "$out/kernels.h"
[ "$(grep -c '^alignas(16) static' "$out/kernels.h")" = 4 ]
# `AIL_DEMUCS_GPU=bk32`: the same text with 32 columns a step
mkdir "$out/bk32"
sed 's/#define DM_BK 16$/#define DM_BK 32/' "$out/kernels.h" > "$out/bk32/kernels.h"
grep -q '#define DM_BK 32$' "$out/bk32/kernels.h"
# BN WM XH PF FBK FTR WF, each built and run beside the others
run() {
    g++ "${flags[@]}" -std=c++20 -Wno-attributes -DDM_BN=$1 -DDM_WM=$2 -DDM_XH=$3 -DDM_PF=$4 -DDM_FBK=$5 -DDM_FTR=$6 -DDM_WF=$7 \
        -I"$out" -Itools/media -o "$out/sim$1$2$3$4$5$6$7" tools/media/demucs_gpu_sim.cpp
    "$out/sim$1$2$3$4$5$6$7"
}
pids=()
# the first three are demucs's defaults, the next two the aligner's
for cfg in "64 2 0 0 32 2 0" "32 2 0 0 32 2 0" "16 4 0 0 32 2 0" "64 2 0 0 32 1 0" "16 4 0 0 32 1 0" "64 2 0 1 32 1 1" \
    "32 2 0 1 64 1 0" "16 4 0 1 16 1 1" "64 2 1 1 32 2 0" "32 2 1 0 16 2 1" "16 4 1 0 64 1 0"; do
    run $cfg &
    pids+=($!)
done
for cfg in "64 2" "32 2" "16 4"; do
    g++ "${flags[@]}" -std=c++20 -Wno-attributes -DDM_BN=${cfg% *} -DDM_WM=${cfg#* } -DDM_XH=0 -DDM_PF=0 -DDM_FBK=32 -DDM_FTR=2 -DDM_WF=0 \
        -I"$out/bk32" -Itools/media -o "$out/bk32/sim${cfg% *}" tools/media/demucs_gpu_sim.cpp
    "$out/bk32/sim${cfg% *}" &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
