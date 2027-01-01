#!/bin/bash
# Start of an MLX 4-bit directory on the GPU: 0.1.0 (A), the new program on the same directory (B), and on a laid-out copy (C).
#   mlx-start.sh OLD NEW MODEL_DIR WORK_DIR [PAIRS]     writes WORK_DIR/laid-out (the size of the model)
set -u
old=$1; new=$2; m=$3; w=$4; n=${5:-5}
p=$(python3 -c 'print("The lighthouse keeper wrote down the weather, the ships and the tide every evening. " * 18)')
"$new" align "$m" "$w/laid-out" || { echo "FAIL: align"; exit 1; }
cat "$m"/*.safetensors "$w"/laid-out/*.safetensors > /dev/null
go() { o=$(/usr/bin/time -l "$1" "$2" "$p" -n 32 --temp 0 --gpu-token stdh 2>&1 >/dev/null); echo "$3 | $(grep -E '^load [0-9]' <<<"$o") | $(grep ' real ' <<<"$o") | $(grep 'peak memory' <<<"$o") | ids $(grep '^ids' <<<"$o" | shasum | cut -c1-12) words $(grep '^ids' <<<"$o" | wc -w)"; }
for d in "$m" "$w/laid-out"; do echo "== parts of the new start: $d"; AIL_GPU_MAP_REPORT=1 AIL_LLM_LOAD_LOG=1 "$new" "$d" "$p" -n 32 --temp 0 --gpu-token stdh 2>&1 >/dev/null | grep -E '^load|copied' | sort | uniq -c | sort -k2 | head -40; done
for i in $(seq "$n"); do go "$old" "$m" "$i A"; go "$new" "$m" "$i B"; go "$new" "$w/laid-out" "$i C"; done
echo "Now mlx-lm on $m, the same prompt, 32 tokens, temperature 0: wall time, its prompt and generation speeds, peak footprint."
