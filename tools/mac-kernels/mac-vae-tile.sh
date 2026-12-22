#!/usr/bin/env bash
# Lane mac-gpu-check: why did the 30 s VAE decode take 64 s (Dec 20: the 180 s decode took 36.6 s)? Decodes the same
# latents (acestep.cpp's dumped dit_x0 of the 30 s song, and that 6 times over for 180 s) with std.gpu.conv's 128 x 128
# tiles (default since AIL 2838) and the old 64 x 64 (AIL_GPU_CONV_TILE=64). BIN=/path/ail-llm (head 5c1e303c or later)
# is required; OLD=/path/ail-llm at 0f50e6d (Dec 20) is optional. Book: 8 cores, 4096 MB, 20 min, GPU, quiet.
set -uo pipefail
W="$HOME/ail-train-work/mac-gpu-check"
BIN="${BIN:?set BIN to an ail-llm binary}"
D=""; for d in "$W"/dit-*/dump; do [ -f "$d/dit_x0.bin" ] && D="$d"; done
[ -n "$D" ] || { echo "no dump/dit_x0.bin under $W/dit-*"; exit 1; }
VAE="$W/models/vae-BF16.gguf"
[ -e "$VAE" ] || { echo "no $VAE"; exit 1; }
RES="$W/vae-$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$RES"
python3 - "$D/dit_x0.bin" "$RES" <<'PY'
import sys
b = open(sys.argv[1], 'rb').read()[12:]
open(sys.argv[2] + '/s30.vae', 'wb').write(b)
open(sys.argv[2] + '/s180.vae', 'wb').write(b * 6)
PY
echo "# VAE tile check, $(date -u); latents from $D" | tee "$RES/result.md"
ls -l "$VAE" | tee -a "$RES/result.md"
run() { # label bin tile secs
  local lab="$1" bin="$2" tile="$3" s="$4"
  if pgrep -x Discord >/dev/null; then echo "Discord open, stopping" | tee -a "$RES/result.md"; exit 1; fi
  env AIL_GPU_CONV_TILE="$tile" AIL_VAE_TIME=1 /usr/bin/time -l "$bin" ace vae decode "$VAE" "$RES/s$s.vae" "$RES/$lab.wav" \
    --format wav32 --chunk 256 --overlap 32 --gpu >"$RES/$lab.log" 2>&1 &
  local p=$! t=0
  while kill -0 $p 2>/dev/null; do
    sleep 2; t=$((t+2))
    r=$(ps -axo rss=,comm= | awk '/ail-llm$/{s+=$1} END{print s+0}')
    if [ "$r" -gt $((6*1024*1024)) ] || [ $t -gt 600 ]; then pkill -P $p; kill $p 2>/dev/null; echo "$lab: stopped (rss ${r} KB, ${t} s)" | tee -a "$RES/result.md"; fi
  done
  wait $p; local rc=$?
  echo "## $lab (exit $rc)" | tee -a "$RES/result.md"
  grep -E 'gpu |decode|window|real|peak memory footprint|failed|error' "$RES/$lab.log" | tee -a "$RES/result.md"
}
for s in 30 180; do
  for r in 1 2; do
    run "s$s-tile128-$r" "$BIN" "" "$s"
    run "s$s-tile64-$r" "$BIN" 64 "$s"
  done
  [ -n "${OLD:-}" ] && run "s$s-dec20" "$OLD" "" "$s"
  python3 - "$RES" "$s" <<'PY' | tee -a "$RES/result.md"
import sys, struct, math, os
res, s = sys.argv[1], sys.argv[2]
def load(p):
    b = open(p, 'rb').read(); i = b.index(b'data') + 8; n = (len(b) - i) // 4
    return struct.unpack('<%df' % n, b[i:i + 4 * n])
def snr(a, b):
    x, y = load(a), load(b)
    e = sum((p - q) ** 2 for p, q in zip(x, y)); t = sum(q * q for q in y)
    return 10 * math.log10(t / max(e, 1e-30))
ref = '%s/s%s-tile128-1.wav' % (res, s)
for other in ('tile64-1', 'dec20'):
    p = '%s/s%s-%s.wav' % (res, s, other)
    if os.path.exists(p) and os.path.exists(ref):
        print('%s s: tile128 vs %s: %.1f dB' % (s, other, snr(ref, p)))
PY
done
rm -f "${RES:?}"/*.wav "${RES:?}"/*.vae
echo "done $(date -u); logs in $RES" | tee -a "$RES/result.md"
