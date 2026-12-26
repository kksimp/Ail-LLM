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
# the kernels' text out of the AIL strings, the tiles as static arrays
sed -n '/_MSL := """/,/^"""/p' src/media/flux_coop.ail | sed -e '/_MSL := """/d' -e '/^"""/d' -e 's/\\{/{/g' -e 's/\\\\/\\/g' \
    -e 's/^\( *#define TILE(type, name, n)\) threadgroup/\1 alignas(16) static/' > "$out/kernels.h"
[ "$(grep -c 'alignas(16) static' "$out/kernels.h")" = 2 ]
pids=()
# rounded attention or exact, outputs a tile of Winograd's product, gated product or plain, tiles as numbers or as vectors
for cfg in "0 32 0 0" "1 64 1 0" "0 64 1 1" "1 32 0 1"; do
    set -- $cfg
    ( g++ "${flags[@]}" -std=c++20 -Wno-attributes -DFC_SPLIT=$1 -DWC_BN=$2 -DFP_GLU=$3 -DTILE_VEC=$4 -I"$out" -Itools/media -o "$out/sim$1$4" tools/media/coop_gpu_sim.cpp && "$out/sim$1$4" ) &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
