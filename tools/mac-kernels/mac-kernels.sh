#!/usr/bin/env bash
# Lane mac-gpu-check, Mac job 3: the music DiT step with AIL PR 2907's kernels (windowed flash attention, MLX-shaped Q8_0
# product) on top of Ail-LLM PR 498. Times 8 steps (30 s turbo, 750 frames) old kernels vs new, with x0 against
# acestep.cpp's, on the inputs mac-dit-check.sh dumped. Needs that run's dump/ folder. Self-contained (the patch is below).
# Book: 8 cores, 6144 MB, 30 min, GPU, quiet. Prints text only.
set -uo pipefail
W="$HOME/ail-train-work/mac-gpu-check"; cd "$W" || exit 1
D=""; for d in "$W"/dit-*/dump; do [ -f "$d/noise.bin" ] && [ -f "$d/dit_x0.bin" ] && D="$d"; done
[ -n "$D" ] || { echo "no dump/ with noise.bin and dit_x0.bin under $W/dit-*"; exit 1; }
DIT="$W/models/acestep-v15-turbo-Q8_0.gguf"
[ -e "$DIT" ] || { music="$HOME/Documents/Projects/music"; [ -d "$music/engine" ] || music="/Volumes/MacApkDrive/MovedFromMac/Users/macintosh/Documents/Projects/music"; DIT="$(find "$music/engine/models" -name 'acestep-v15-turbo-Q8_0.gguf' | head -1)"; }
[ -n "$DIT" ] && [ -e "$DIT" ] || { echo "no turbo DiT"; exit 1; }
RES="$W/kern-$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$RES"; OUT="$RES/result.md"
[ -d Ail-LLM/.git ] || git clone -q https://github.com/kksimp/Ail-LLM || exit 1
# The patch is committed as K, so the ready binary from ail-linux can be used: AIL=/path/cross-ail.sh BUILD_ONLY=1, then SKIP_BUILD=1.
K=3bf0941fc147a199bed65105ca2dd33917069a5f
if [ -z "${SKIP_BUILD:-}" ]; then
  git -C Ail-LLM fetch -q origin "$K" && git -C Ail-LLM checkout -qf --detach "$K" || exit 1
  rm -f Ail-LLM/build/ail-llm
  (cd Ail-LLM && ./run.sh build) >"$RES/build.log" 2>&1 || { tail -20 "$RES/build.log"; echo "build failed"; exit 1; }
fi
[ "$(git -C Ail-LLM rev-parse HEAD)" = "$K" ] && [ -x Ail-LLM/build/ail-llm ] || { echo "no build of $K"; exit 1; }
[ -z "${BUILD_ONLY:-}" ] || { echo "built $K"; exit 0; }
LLM="$W/Ail-LLM/build/ail-llm"
echo "# DiT step with PR 2907 kernels, $(date -u); ail-llm $(git -C Ail-LLM rev-parse --short HEAD)+patch" | tee "$OUT"
echo "inputs: $D" | tee -a "$OUT"
export AIL_ACE_GPU_SPLIT=1
run() { # label env...
  local lab="$1" od="$RES/$1"; shift
  if pgrep -x Discord >/dev/null; then echo "Discord open, stopping" | tee -a "$OUT"; exit 1; fi
  env "$@" /usr/bin/time -l "$LLM" ace-dit "$DIT" "$D" "$od" --gpu >"$od.log" 2>&1 &
  local p=$! t=0
  while kill -0 $p 2>/dev/null; do
    sleep 2; t=$((t+2))
    r=$(ps -axo rss=,comm= | awk '/ail-llm$/{s+=$1} END{print s+0}')
    if [ "$r" -gt $((6*1024*1024)) ] || [ $t -gt 600 ]; then pkill -P $p; kill $p 2>/dev/null; echo "$lab: stopped (rss ${r} KB, ${t} s)" | tee -a "$OUT"; fi
  done
  wait $p
  echo "## $lab" | tee -a "$OUT"
  grep -E 'whole step|\] [0-9]+ frames|\[DiT\] Step|step split|failed|peak memory footprint' "$od.log" | tee -a "$OUT"
  python3 - "$od/dit_x0.bin" "$D/dit_x0.bin" <<'PY' | tee -a "$OUT"
import sys, struct, math
def load(p):
    b = open(p, 'rb').read(); nd = struct.unpack('<i', b[:4])[0]; n = len(b) // 4 - 1 - nd
    return struct.unpack('<%df' % n, b[4 + 4 * nd:])
try:
    a, b = load(sys.argv[1]), load(sys.argv[2])
    e = sum((x - y) ** 2 for x, y in zip(a, b)); s = sum(y * y for y in b)
    print('x0 vs acestep.cpp Metal: %.1f dB' % (10 * math.log10(s / max(e, 1e-30))))
except Exception as ex:
    print('no x0 comparison (%s)' % ex)
PY
}
run old AIL_ACE_GPU_GEMM=k AIL_ACE_GPU_FLASH=old
run new AIL_ACE_NONE=1
run new-float "AIL_ACE_GPU_GEMM=32 64 32 q8"
run attn-only AIL_ACE_GPU_GEMM=k
run new-again AIL_ACE_NONE=1
echo "done $(date -u); logs in $RES" | tee -a "$OUT"
