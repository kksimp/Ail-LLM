#!/usr/bin/env bash
# Checks the music VAE's SIMD-group product (src/media/acevae_gpu_simd.ail, Metal) without a GPU: the kernel runs as C++
# (avae_gpu_sim.cpp) in Apple's fragment layout against a double-precision reference, for every tile acevae_gpu.ail and
# seedvc_voc_gpu.ail ask for. From the repository root. `asan` adds the address and undefined-behaviour sanitizers (about 10x slower).
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
flags=(-O2)
[ "${1:-}" = asan ] && flags=(-O1 -g -fsanitize=address,undefined)
# the kernel's text out of the AIL string, the Metal-only lines and address spaces out, the tiles as static arrays
sed -n '/^AVAE_SIMD_MSL := """/,/^"""/p' src/media/acevae_gpu_simd.ail | sed -e '1d' -e '$d' -e 's/\\{/{/g' -e 's/\\\\/\\/g' \
    -e '/#include/d' -e '/using namespace metal;/d' -e 's/_Pragma("clang loop unroll(full)")//' -e 's/<thread /</g' \
    -e 's/^ *threadgroup float \([a-z]*\)\[/alignas(16) static float \1[/' > "$out/kernels.h"
[ "$(grep -c '^alignas(16) static' "$out/kernels.h")" = 2 ]
# `av_coop`, the tensor cores' (acevae_gpu_coop.ail)
mkdir "$out/coop"
sed -n '/^AVAE_COOP_MSL := """/,/^"""/p' src/media/acevae_gpu_coop.ail | sed -e '1d' -e '$d' -e 's/\\{/{/g' -e 's/\\\\/\\/g' \
    -e '/#include/d' -e '/using namespace metal;/d' \
    -e 's/^ *threadgroup \([a-z]*\) \([a-z]*\)\[/alignas(16) static \1 \2[/' > "$out/coop/kernels.h"
[ "$(grep -c '^alignas(16) static' "$out/coop/kernels.h")" = 4 ]
pids=()
# BM BN WM WF PF; the music VAE takes 32 128 and 64 16 with WF 0, the vocoder 64 by 64, 48, 24 and 16 with WF 1
for cfg in "64 64 2 1 0" "64 48 2 1 0" "64 24 4 1 0" "64 16 4 1 0" "64 64 2 0 0" "64 16 4 0 0" "64 64 2 1 1" "64 16 4 1 1" "64 128 2 0 1" "32 128 2 0 0" "32 64 1 0 1" \
    "64 96 2 2 0" "64 48 2 2 1" "64 24 4 2 0" "64 64 2 2 0"; do
    (
        read -r bm bn wm wf pf <<< "$cfg"
        bin="$out/sim${cfg// /-}"
        g++ "${flags[@]}" -std=c++20 -Wno-attributes -DAV_BM=$bm -DAV_BN=$bn -DAV_WM=$wm -DAV_WF=$wf -DAV_PF=$pf \
            -I"$out" -Itools/media -o "$bin" tools/media/avae_gpu_sim.cpp
        "$bin"
    ) &
    pids+=($!)
done
# BM BN WN CK WF SPLIT
for cfg in "64 128 4 32 0 1" "64 64 4 32 0 0" "128 128 4 32 0 1" "64 32 2 32 0 1" "128 16 1 16 0 1" "64 96 2 32 2 1" "128 48 1 16 2 1" "64 32 2 32 2 0"; do
    (
        read -r bm bn wn ck wf sp <<< "$cfg"
        bin="$out/coop/sim${cfg// /-}"
        g++ "${flags[@]}" -std=c++20 -Wno-attributes -DAC_BM=$bm -DAC_BN=$bn -DAC_WN=$wn -DAC_CK=$ck -DAC_WF=$wf -DAC_SPLIT=$sp \
            -I"$out/coop" -Itools/media -o "$bin" tools/media/avae_gpu_sim.cpp
        "$bin"
    ) &
    pids+=($!)
done
bad=0
for p in "${pids[@]}"; do wait "$p" || bad=1; done
exit $bad
