#!/bin/bash
# Start of an MLX 4-bit directory as MLX wrote it: its stacked matrices copied on one core (A) and on several (B), one program.
#   mlx-copy.sh PROGRAM MODEL_DIR [PAIRS]     writes nothing; about 2 minutes; quiet Mac
set -u
new=$1; m=$2; n=${3:-7}
p="The lighthouse keeper wrote down the weather, the ships and the tide every evening."
cat "$m"/*.safetensors > /dev/null
go() { o=$(AIL_GPU_AHEAD=$1 AIL_LLM_LOAD_LOG=1 /usr/bin/time -l "$new" "$m" "$p" -n 16 --temp 0 --gpu-token stdh 2>&1 >/dev/null); echo "$2 | $(grep 'matrices on the device' <<<"$o") | $(grep -E '^load [0-9]' <<<"$o") | $(grep ' real ' <<<"$o") | $(grep 'peak memory' <<<"$o") | ids $(grep '^ids' <<<"$o" | shasum | cut -c1-12) words $(grep '^ids' <<<"$o" | wc -w)"; }
go 1 "warm-up"
echo "== every part of the start, several cores"; AIL_LLM_LOAD_LOG=1 "$new" "$m" "$p" -n 16 --temp 0 --gpu-token stdh 2>&1 >/dev/null | grep '^load'
for i in $(seq "$n"); do go 0 "$i A"; go 1 "$i B"; done
