#!/bin/bash
# Start time and memory of a GGUF model on the GPU: the 0.1.0 program (A) against the new one (B).
#   mac-start.sh OLD NEW MODEL.gguf [PAIRS]
set -u
old=$1; new=$2; m=$3; n=${4:-5}
p=$(python3 -c 'print("The lighthouse keeper wrote down the weather, the ships and the tide every evening. " * 18)')
run() { /usr/bin/time -l "$1" "$m" "$p" -n 32 --temp 0 --gpu-token stdh 2>&1 >/dev/null | grep -E '^load [0-9]|^ids|real|peak memory footprint|maximum resident'; }
cat "$m" > /dev/null
echo "== parts of the new start"; AIL_LLM_LOAD_LOG=1 "$new" "$m" "$p" -n 32 --temp 0 --gpu-token stdh 2>&1 >/dev/null | grep '^load'
echo "== the new start with the check through every layer"; AIL_LLM_GPU_CHECK=all AIL_LLM_LOAD_LOG=1 "$new" "$m" "$p" -n 32 --temp 0 --gpu-token stdh 2>&1 >/dev/null | grep '^load'
echo "== the new start with the check through a layer of each kind"; AIL_LLM_GPU_CHECK=cut AIL_LLM_LOAD_LOG=1 "$new" "$m" "$p" -n 32 --temp 0 --gpu-token stdh 2>&1 >/dev/null | grep -E '^load|load check'
for i in $(seq "$n"); do echo "-- pair $i A"; run "$old"; echo "-- pair $i B"; run "$new"; done
echo "== growing caches: 1,500 tokens out, the ids must be the same"
for b in "$old" "$new"; do "$b" "$m" "$p" -n 1500 --temp 0 --gpu-token stdh 2>&1 >/dev/null | grep '^ids' > /tmp/start-ids.$$ || echo "FAIL: no ids line"; wc -w < /tmp/start-ids.$$; shasum < /tmp/start-ids.$$; done; : > /tmp/start-ids.$$
