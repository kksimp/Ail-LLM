#!/usr/bin/env bash
# Checks the products of src/media/whisper_gpu_mul.ail (Metal only) without a GPU: they run as C++ (whisper_mul_sim.cpp) in
# Apple's fragment layout against sums in double precision, in every shape they are compiled for and some more. From the
# repository root. `asan` adds the address and undefined-behaviour sanitizers.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
flags=(-O2)
[ "${1:-}" = asan ] && flags=(-O1 -g -fsanitize=address,undefined)
# the kernels' text out of the AIL string, the Metal-only lines and address spaces out
sed -n '/^WM_MSL := """/,/^"""/p' src/media/whisper_gpu_mul.ail | sed -e '1d' -e '$d' -e 's/\\{/{/g' -e 's/\\\\$/\\/' -e '/#include/d' \
    -e '/using namespace metal;/d' -e 's/_Pragma("clang loop unroll(full)")//' -e 's/<thread /</g' > "$out/kernels.h"
run() {
    echo -n "$* : "
    g++ "${flags[@]}" -std=c++20 -Wno-attributes -fno-strict-aliasing -I"$out" -Itools/media "$@" -o "$out/sim" tools/media/whisper_mul_sim.cpp
    "$out/sim"
}
for t in "1 2" "4 4" "4 2" "2 4"; do
    set -- $t
    for g in "0 0" "1 0" "0 1" "1 1"; do run -DTHREADS=32 -DWM_WIDE=1 -DWM_TM="$1" -DWM_TN="$2" -DWM_GELU="${g% *}" -DWM_PACK="${g#* }"; done
done
for n in 2 4 6 8; do
    for r in 2 4 8; do run -DTHREADS=256 -DWM_WIDE=0 -DWM_NT=$n -DWM_R=$r -DWM_GELU=$((r == 4)); done
done
