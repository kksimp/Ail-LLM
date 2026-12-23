#!/usr/bin/env bash
# Checks the Q8_0 products of src/media/packed_q8_gpu.ail (Metal only) without a GPU: every shape runs as C++ (packed_q8_sim.cpp)
# in Apple's fragment layout against a double-precision reference. From the repository root. `asan` adds the address and
# undefined-behaviour sanitizers.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
flags=(-O2)
[ "${1:-}" = asan ] && flags=(-O1 -g -fsanitize=address,undefined -fno-sanitize=alignment)
# the kernels' text out of the AIL string, the Metal-only lines and address spaces out
take() { sed -n "/^$1 := \"\"\"/,/^\"\"\"/p" src/media/packed_q8_gpu.ail | sed -e '1d' -e '$d'; }
{ take PQ_HEAD; echo '#ifdef PQ_NUMBERS'; take PQ_PLAIN; echo '#else'; take PQ_MSL; echo '#endif'; } | sed -e 's/\\{/{/g' -e '/#include/d' \
    -e '/using namespace metal;/d' -e 's/_Pragma("clang loop unroll(full)")//' -e 's/<thread /</g' > "$out/kernels.h"
pids=()
# the check kernel, number by number
for p in 0 1; do for g in 0 1; do
    g++ "${flags[@]}" -std=c++20 -Wno-attributes -fno-strict-aliasing -DPQ_NUMBERS -DPQ_ST=4 -DPQ_SR=4 -DPQ_PACKED=$p -DPQ_HF=0 \
        -DPQ_GLU=$g -I"$out" -Itools/media -o "$out/plain$p$g" tools/media/packed_q8_sim.cpp
    echo -n "plain: "
    "$out/plain$p$g"
done; done
for shape in "4 4" "6 4" "4 6" "6 6" "8 4" "2 2"; do
    for p in 0 1; do for h in 0 1; do for g in 0 1; do
        set -- $shape
        n="$out/sim$1$2$p$h$g"
        (g++ "${flags[@]}" -std=c++20 -Wno-attributes -fno-strict-aliasing -DPQ_ST="$1" -DPQ_SR="$2" -DPQ_PACKED=$p -DPQ_HF=$h \
            -DPQ_GLU=$g -I"$out" -Itools/media -o "$n" tools/media/packed_q8_sim.cpp && "$n") &
        pids+=($!)
        [ $((${#pids[@]} % $(nproc))) = 0 ] && wait "${pids[@]: -$(nproc)}"
    done; done; done
done
bad=0
for p in "${pids[@]}"; do wait "$p" || bad=1; done
exit $bad
