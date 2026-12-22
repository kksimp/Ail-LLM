#!/usr/bin/env bash
# Lane mac-gpu-check. A: ace-synth memory with and without unmapping the DiT file (30 s Final, 10 steps).
# B (needs a quiet Mac): VAE decode ms and peak with 512 / 384 / 256 frame windows, 30 s and 180 s, 3 rounds.
# Usage: OLD=<ail-llm of main> NEW=<ail-llm of the branch> REQ=<comparison 1's final.json> MODELS=<model folder> bash mac-unmap-chunk.sh
# GPU; 4 cores; peak under 4000 MB; about 15 minutes. Prints text only.
set -uo pipefail
: "${OLD:?}" "${NEW:?}" "${REQ:?}" "${MODELS:?}"
W="$HOME/ail-train-work/synth-mem/unmap-$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$W"
mk() { python3 - "$REQ" "$W/$1.json" "$2" "$3" <<'PY'
import json, sys
r = json.load(open(sys.argv[1])); steps, secs = int(sys.argv[3]), int(sys.argv[4])
r["inference_steps"] = steps; r["duration"] = secs
if secs != 30: r.pop("audio_codes", None)
json.dump(r, open(sys.argv[2], "w"))
PY
}
mk mem 10 30; mk s30 2 30; mk s180 2 180
run() { # label bin request [env...]
  local label="$1" bin="$2" req="$3"; shift 3
  env "$@" /usr/bin/time -l "$bin" ace-synth --models "$MODELS" --request "$W/$req.json" --vae-chunk 256 --vae-overlap 32 --device MTL0 >"$W/$label.log" 2>&1
  local rc=$?
  echo "$label rc=$rc | $(grep -o 'VAE-Decode Batch0\] Decode: [0-9]* ms' "$W/$label.log" | grep -o '[0-9]* ms') | track $(grep -o 'track: [0-9]* ms' "$W/$label.log" | grep -o '[0-9]*') ms | peak footprint $(awk '/peak memory footprint/{printf "%.2f GiB", $1/1073741824}' "$W/$label.log") | wav $(shasum -a 256 "$W/${req}0.wav" | cut -c1-16) | swap $(sysctl -n vm.swapusage | grep -o 'used = [0-9.]*M' | grep -o '[0-9.]*M')"
}
echo "== A: memory"
for b in OLD NEW; do
  bin="${!b}"; run "mem-$b" "$bin" mem AFRONT_MEM=1
  grep '^\[Mem\]' "$W/mem-$b.log"
done
echo "== B: windows (quiet)"
for round in 1 2 3; do
  for req in s30 s180; do
    for c in 512 384 256; do run "$req-w$c-r$round" "$NEW" "$req" AIL_VAE_GPU_CHUNK=$c; done
  done
done
echo "results in $W"
