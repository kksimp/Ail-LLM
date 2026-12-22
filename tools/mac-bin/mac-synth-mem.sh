#!/usr/bin/env bash
# Lane mac-gpu-check, Mac job: ace-synth's memory per phase, 30 s Final (SFT) and Draft (turbo), --device MTL0.
# At each [Mem] line the program pauses 5 s and this takes `vmmap --summary` (footprint now, peak so far, by region).
# Usage: bash mac-synth-mem.sh [REF]     Needs about 4 GB of RAM, GPU, ~6 minutes; no quiet Mac needed. Prints text.
set -uo pipefail
REF="${1:-claude/project-thread-yafo5g}"
ENGINE="$HOME/Documents/Projects/music/engine"
[ -d "$ENGINE" ] || ENGINE="/Volumes/MacApkDrive/MovedFromMac/Users/macintosh/Documents/Projects/music/engine"
W="$HOME/ail-train-work/synth-mem"; mkdir -p "$W/models"
RES="$W/results-$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$RES"
for f in Qwen3-Embedding-0.6B-Q8_0.gguf vae-BF16.gguf acestep-v15-sft-Q8_0.gguf acestep-v15-turbo-Q8_0.gguf; do
  [ -f "$W/models/$f" ] && continue
  old="$(ls "$HOME"/ail-train-work/*/models/"$f" 2>/dev/null | head -1)"
  if [ -n "$old" ]; then ln "$old" "$W/models/$f"; continue; fi
  [ "$(df -g "$HOME" | awk 'NR==2{print $4}')" -ge 14 ] || { echo "STOP: under 14 GB free, not copying $f"; exit 1; }
  cp "$ENGINE/models/gguf/$f" "$W/models/$f"
done
[ -d "$W/Ail-LLM/.git" ] || git clone -q https://github.com/kksimp/Ail-LLM "$W/Ail-LLM"
git -C "$W/Ail-LLM" fetch -q origin "$REF" && git -C "$W/Ail-LLM" checkout -q --detach FETCH_HEAD || exit 1
echo "ail-llm $(git -C "$W/Ail-LLM" rev-parse --short HEAD)"
(cd "$W/Ail-LLM" && ./run.sh build) >"$RES/build.log" 2>&1 || { tail -20 "$RES/build.log"; exit 1; }
BIN="${BIN:-$W/Ail-LLM/build/ail-llm}"
req() { printf '{"synth_model":"%s","caption":"Upbeat indie pop with bright electric guitars, punchy drums and a female vocal","lyrics":"[verse]\\nWalking down the open road\\nSunlight on my face\\n[chorus]\\nWe are running free tonight","bpm":120,"keyscale":"G major","timesignature":"4","vocal_language":"en","duration":30,"inference_steps":%s,"guidance_scale":%s,"shift":%s,"seed":42,"output_format":"wav16"}\n' "$@"; }
for c in final draft; do
  if [ $c = final ]; then req acestep-v15-sft-Q8_0.gguf 10 7.0 1.0 >"$RES/$c.json"; else req acestep-v15-turbo-Q8_0.gguf 8 1.0 3.0 >"$RES/$c.json"; fi
  echo "== $c"
  : >"$RES/$c.log"
  AFRONT_MEM=wait /usr/bin/time -l "$BIN" ace-synth --models "$W/models" --request "$RES/$c.json" --device MTL0 >"$RES/$c.log" 2>&1 &
  tp=$!; seen=0
  while kill -0 $tp 2>/dev/null; do
    n=$(grep -c '^\[Mem\]' "$RES/$c.log")
    if [ "$n" -gt "$seen" ]; then
      seen=$n; sleep 1
      pid=$(pgrep -P $tp | head -1)
      grep '^\[Mem\]' "$RES/$c.log" | tail -1
      vmmap --summary "$pid" >"$RES/$c-$n.vmmap" 2>&1
      grep -E '^Physical footprint|^TOTAL' "$RES/$c-$n.vmmap"
      awk '/^REGION TYPE/{on=1} on' "$RES/$c-$n.vmmap" | grep -E 'REGION TYPE|IOAccelerator|IOSurface|MALLOC|VM_ALLOCATE|mapped file|owned unmapped|Stack' 
    fi
    sleep 0.3
  done
  wait $tp; echo "exit $?"
  grep -E 'maximum resident|peak memory footprint|swaps|Total|track:|weights up|FATAL|ERROR' "$RES/$c.log"
  sysctl -n vm.swapusage
done
echo "results in $RES"
