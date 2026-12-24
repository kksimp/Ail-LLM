#!/usr/bin/env bash
# Checks the kernels of src/media/demucs_gpu_pack.ail (`ail-llm demucs --gpu` on Metal) without a GPU: they run as C++
# (demucs_pack_sim.cpp) in Apple's fragment layout against a double-precision reference. From the repository root. `asan` adds
# the address and undefined-behaviour sanitizers.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
flags=(-O2)
[ "${1:-}" = asan ] && flags=(-O1 -g -fsanitize=address,undefined)
# the kernels' text out of the AIL strings, the Metal-only lines and address spaces out
text() { sed -n "/^$1 := \"\"\"/,/^\"\"\"/p" "$2" | sed -e '1d' -e '$d' -e 's/\\{/{/g' -e 's/\\\\/\\/g' -e '/#include/d' -e '/using namespace metal;/d' \
    -e 's/_Pragma("clang loop unroll(full)")//' -e 's/<thread /</g'; }
text DMP_MSL src/media/demucs_gpu_pack.ail > "$out/dmp.h"
# the packing alone: the product after it belongs to packed_gpu_sim.sh
text PK_MSL src/media/packed_gpu.ail | sed -n '/kernel void pk_pack/,/^    }/p' > "$out/pack.h"
pids=()
# keys and values, hidden numbers, TR, NB, PAN; the first is the default. `pk_open` packs strips of 4 fragments
for v in "float float 2 2 4" "half float 2 4 4" "float float 2 4 0" "half half 1 2 1" "half half 3 4 2" "float half 4 2 4"; do
    (
        read -r kt ht tr nb pan <<< "$v"
        exe="$out/sim${v// /_}"
        g++ "${flags[@]}" -std=c++20 -Wno-attributes -fno-strict-aliasing -DDP_KT="$kt" -DDP_HT="$ht" -DDP_TR="$tr" -DDP_NB="$nb" -DDP_PAN="$pan" -DPK_NJ=4 -DPK_R=32 \
            -DKT_HALF="$([ "$kt" = half ] && echo 1 || echo 0)" -DHT_HALF="$([ "$ht" = half ] && echo 1 || echo 0)" \
            -I"$out" -Itools/media -o "$exe" tools/media/demucs_pack_sim.cpp
        r=$("$exe") || { echo "$v: FAIL $r"; exit 1; }
        echo "$v: $r"
    ) &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
