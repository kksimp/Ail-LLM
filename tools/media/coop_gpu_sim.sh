#!/usr/bin/env bash
# Checks the tensor-core kernels of src/media/flux_coop.ail (`flux --gpu` and `esrgan --gpu` on an NVIDIA card) without a GPU:
# they run as C++ (coop_gpu_sim.cpp) against double-precision references. From the repository root. `asan` adds the address
# and undefined-behaviour sanitizers.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
flags=(-O2)
[ "${1:-}" = asan ] && flags=(-O1 -g -fsanitize=address,undefined)
# both kernels' text out of the AIL strings, the tiles as static arrays
sed -n '/_MSL := """/,/^"""/p' src/media/flux_coop.ail | sed -e '/_MSL := """/d' -e '/^"""/d' -e 's/\\{/{/g' -e 's/\\\\/\\/g' \
    -e 's/^ *threadgroup \(half\|float\) \([a-z]*\)\[/alignas(16) static \1 \2[/' > "$out/kernels.h"
[ "$(grep -c '^alignas(16) static' "$out/kernels.h")" = 7 ]
pids=()
for cfg in "0 32" "1 64"; do
    set -- $cfg
    ( g++ "${flags[@]}" -std=c++20 -Wno-attributes -DFC_SPLIT=$1 -DWC_BN=$2 -I"$out" -Itools/media -o "$out/sim$1" tools/media/coop_gpu_sim.cpp && "$out/sim$1" ) &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
