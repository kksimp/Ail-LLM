#!/bin/bash
# A GGUF file in parts, mapped shared on macOS: BEFORE (A) and NEW (B) on the parts, and NEW on the whole file (W).
#   split-start.sh BEFORE NEW MODEL.gguf WORK_DIR LLAMA_GGUF_SPLIT [PAIRS]   writes the parts (the size of the model) to WORK_DIR
set -u
old=$1; new=$2; m=$3; w=$4; s=$5; n=${6:-4}
"$s" --split --split-max-size 400M "$m" "$w/parts" > /dev/null || { echo "FAIL: split"; exit 1; }
f=$(ls "$w"/parts-00001-of-*.gguf); cat "$m" "$w"/parts-*.gguf > /dev/null
p=$(python3 -c 'print("The lighthouse keeper wrote down the weather, the ships and the tide every evening. " * 18)')
go() { o=$(/usr/bin/time -l "$1" "$2" "$p" -n 32 --temp 0 --gpu-token stdh 2>&1 >/dev/null); echo "$3 | $(grep -E '^load [0-9]' <<<"$o") | $(grep ' real ' <<<"$o") | $(grep 'peak memory' <<<"$o") | ids $(grep '^ids' <<<"$o" | shasum | cut -c1-12) words $(grep '^ids' <<<"$o" | wc -w)"; }
for i in $(seq "$n"); do go "$old" "$f" "$i A"; go "$new" "$f" "$i B"; go "$new" "$m" "$i W"; done
echo "Left for ~/mac-share/clean: $w/parts-*"
