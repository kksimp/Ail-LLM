#!/bin/bash
# The first start after an install: macOS keeps compiled kernels by program name, so each cold run is a copy with a new name.
#   first-start.sh BEFORE NEW MODEL.gguf WORK_DIR [ROUNDS]
# A = BEFORE, B = NEW with AIL_GPU_AHEAD=0, C = NEW. "warm" is the same copy started again. The ids must be the same everywhere.
set -u
old=$1; new=$2; m=$3; w=$4; n=${5:-5}
p=$(python3 -c 'print("The lighthouse keeper wrote down the weather, the ships and the tide every evening. " * 18)')
cat "$m" > /dev/null
go() { o=$(AIL_LLM_LOAD_LOG=1 /usr/bin/time -l "$1" "$m" "$p" -n 32 --temp 0 --gpu-token stdh 2>&1 >/dev/null)
  echo "$2 | $(grep -E '^load' <<<"$o" | grep -E 'kernels|check|^load [0-9]' | tr '\n' ';') | $(grep ' real ' <<<"$o" | awk '{print $1}') s | ids $(grep '^ids' <<<"$o" | shasum | cut -c1-12) words $(grep '^ids' <<<"$o" | wc -w)"; }
for i in $(seq "$n"); do for a in A B C; do
  f="$w/first-$(date +%s)-$i$a"; [ $a = A ] && cp "$old" "$f" || cp "$new" "$f"
  [ $a = B ] && export AIL_GPU_AHEAD=0 || unset AIL_GPU_AHEAD
  go "$f" "$i $a cold"; go "$f" "$i $a warm"
done; done
echo "Left for ~/mac-share/clean: $w/first-* and the folders first-* under $(getconf DARWIN_USER_CACHE_DIR)"
