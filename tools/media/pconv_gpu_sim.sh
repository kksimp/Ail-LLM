#!/usr/bin/env bash
# Checks the packed convolutions of src/media/pconv_gpu.ail (Metal only) without a GPU: they run as C++ (pconv_gpu_sim.cpp) in
# Apple's fragment layout against a double-precision reference, for every tile the module can compile. From the repository
# root. `asan` adds the address and undefined-behaviour sanitizers.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
flags=(-O2)
[ "${1:-}" = asan ] && flags=(-O1 -g -fsanitize=address,undefined)
# the kernels' text out of the AIL string, the Metal-only lines and address spaces out
sed -n '/^PCONV_MSL := """/,/^"""/p' src/media/pconv_gpu.ail | sed -e '1d' -e '$d' -e 's/\\{/{/g' -e 's/\\\\/\\/g' -e '/#include/d' \
    -e '/using namespace metal;/d' -e 's/_Pragma("clang loop unroll(full)")//' -e 's/<thread /</g' > "$out/kernels.h"
bad=0
# weights, fragments of keys and of heads, a scale an input channel, the plain sums
for group in "0,4,4,0,0 0,4,4,1,0 0,3,6,0,0 0,3,6,1,0" "0,2,8,1,0 0,6,3,1,0 0,4,3,0,0 0,8,1,0,0" "1,4,4,0,0 1,4,3,0,0 1,3,6,0,0 1,8,1,0,0" \
    "2,4,4,0,0 2,4,3,0,0 0,4,4,1,1 1,4,4,0,1"; do
    pids=()
    for cfg in $group; do
        (
            IFS=, read -r w m n ks plain <<< "$cfg"
            g++ "${flags[@]}" -std=c++20 -Wno-attributes -fno-strict-aliasing -DPK_W="$w" -DPK_M="$m" -DPK_N="$n" -DPK_KS="$ks" \
                -DPK_PLAIN="$plain" -I"$out" -Itools/media -o "$out/sim$cfg" tools/media/pconv_gpu_sim.cpp
            "$out/sim$cfg"
        ) &
        pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p" || bad=1; done
done
exit $bad
