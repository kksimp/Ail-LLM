#!/usr/bin/env bash
# Checks the music DiT's attention on tensor cores (src/media/ace_dit_gpu_attn.ail, NVIDIA only) without a GPU: it runs as C++
# (ace_dit_attn_sim.cpp) against a double-precision reference, with whole and part tiles, shared key heads and windows. From the
# repository root. `asan` adds the address and undefined-behaviour sanitizers.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
flags=(-O2)
[ "${1:-}" = asan ] && flags=(-O1 -g -fsanitize=address,undefined)
sed -n '/^ADIT_COOP_MSL := """/,/^"""/p' src/media/ace_dit_gpu_attn.ail | sed -e '1d' -e '$d' -e 's/\\{/{/g' -e 's/\\\\/\\/g' \
    -e 's/^ *threadgroup \(half\|float\) \([a-z]*\)\[/alignas(16) static \1 \2[/' > "$out/kernels.h"
g++ "${flags[@]}" -std=c++20 -Wno-attributes -fno-strict-aliasing -I"$out" -Itools/media -o "$out/sim" tools/media/ace_dit_attn_sim.cpp
"$out/sim"
