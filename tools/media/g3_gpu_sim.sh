#!/usr/bin/env bash
# Checks the SIMD-group kernels of the song planner's steps (src/llm/gq3_step.ail; Metal only) without a GPU: they run as
# C++ (g3_gpu_sim.cpp) against double-precision references. From the repository root. `asan` adds the address and
# undefined-behaviour sanitizers.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
flags=(-O1)
[ "${1:-}" = asan ] && flags=(-O1 -g -fsanitize=address,undefined -fno-sanitize=alignment)
# a kernel source out of its AIL string, the Metal-only lines out, a threadgroup's arrays static
msl() {
    sed -n "/^$1 := \"\"\"/,/^\"\"\"/p" src/llm/gq3_step.ail | sed -e '1d' -e '$d' -e 's/\\{/{/g' -e 's/\\\\/\\/g' \
        -e '/#include/d' -e '/using namespace metal;/d' -e 's/^ *threadgroup \([a-z0-9_]*\) \([a-z]*\)\[/alignas(16) static \1 \2[/'
}
msl G3_MV_MSL > "$out/mv.h"
msl G3_WALK_MSL > "$out/walk.h"
one() { # name, defines
    local n=$1
    shift
    g++ "${flags[@]}" -std=c++20 -Wno-attributes "$@" -I"$out" -Itools/media -o "$out/$n" tools/media/g3_gpu_sim.cpp
    "$out/$n" | sed "s/^/$n: /"
}
pids=()
for f in 2 3; do for nt in 1 2; do
    one "mv$f-$nt-1" -DMV -DG3M_FMT=$f -DG3M_NT=$nt -DG3M_NR=1 -DG3M_XT=float -DG3M_XT4=float4 & pids+=($!)
    one "mv$f-$nt-2h" -DMV -DG3M_FMT=$f -DG3M_NT=$nt -DG3M_NR=2 -DG3M_XT=half -DG3M_XT4=half4 & pids+=($!)
    one "mv$f-$nt-4h" -DMV -DG3M_FMT=$f -DG3M_NT=$nt -DG3M_NR=4 -DG3M_XT=half -DG3M_XT4=half4 & pids+=($!)
done; done
one walk16-2 -DG3W_NQ=2 -DG3W_SG=16 -DG3W_HP=4 -DG3W_KT=float -DTHREADS=512 & pids+=($!)
one walk16-4h -DG3W_NQ=4 -DG3W_SG=16 -DG3W_HP=4 -DG3W_KT=half -DTHREADS=512 & pids+=($!)
one walk8-4 -DG3W_NQ=4 -DG3W_SG=8 -DG3W_HP=4 -DG3W_KT=float -DTHREADS=256 & pids+=($!)
bad=0
for p in "${pids[@]}"; do wait "$p" || bad=1; done
[ $bad = 0 ] && echo ok || { echo FAIL; exit 1; }
