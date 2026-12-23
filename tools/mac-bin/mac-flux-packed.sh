#!/usr/bin/env bash
# Lane flux: the image model's products over unpacked matrices (AIL_FLUX_GEMM=packed) against the default, on Metal.
#   BIN=/path/to/ail-llm bash mac-flux-packed.sh      (GPU, quiet, 4 GB, about 11 minutes)
# 512x512 with eight shapes, each kind of kernel's time at 1024x1024, then 1024x1024 twice each way. Needs the image model at
# ~/ail-train-work/music-flux/model, which is there. Copies, downloads and deletes nothing; writes about 15 MB. One process
# at a time; a run over 7 GB, over its time, or with 1 GB more swap than at its start is killed.
set -uo pipefail
B="${BIN:?set BIN}";
W="$HOME/ail-train-work/music-flux"; mkdir -p "$W"; cd "$W" || exit 1
RES="$W/packed-$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$RES"; OUT="$RES/result.md"
ENG="$HOME/Documents/Projects/music/engine"
[ -d "$ENG" ] || ENG="/Volumes/MacApkDrive/MovedFromMac/Users/macintosh/Documents/Projects/music/engine"
put() { echo "$*" | tee -a "$OUT"; }
die() { put "STOP: $*"; exit 1; }
free_gb() { df -g "$HOME" | awk 'NR==2{print $4}'; }
swap_mb() { sysctl -n vm.swapusage | awk '{for(i=1;i<=NF;i++) if($i=="used"){gsub("M","",$(i+2)); print int($(i+2))}}'; }
ok() { [ "$(free_gb)" -ge 10 ] || die "under 10 GB free disk"; if pgrep -x Discord >/dev/null; then die "Discord is open"; fi; }
now() { python3 -c 'import time; print(time.time())'; }
tree() { local p all="$1" n; p="$1"; while [ -n "$p" ]; do n="$(for q in $p; do pgrep -P "$q"; done | tr '\n' ' ')"; all="$all $n"; p="$(echo $n)"; done; echo $all; }
# run NAME LIMIT_S cmd...: its output in $RES/NAME.log; sets WALL (s), RSS and FOOT (MB), RC
run() {
  local name="$1" limit="$2" log="$RES/$1.log" s0 t0 pid why="" r; shift 2; ok
  s0=$(swap_mb); t0=$(now)
  /usr/bin/time -l "$@" >"$log" 2>&1 & pid=$!
  while kill -0 $pid 2>/dev/null; do
    sleep 1; r=$(ps -o rss= -p "$(tree $pid | tr ' ' ',')" 2>/dev/null | awk '{s+=$1} END{print int(s/1024)}')
    [ "${r:-0}" -gt 7168 ] && why="over 7 GB"
    [ $(( $(date +%s) - ${t0%.*} )) -gt "$limit" ] && why="past $limit s"
    [ $(( $(swap_mb) - s0 )) -gt 1024 ] && why="1 GB of swap"
    if [ -n "$why" ]; then kill -9 $(tree $pid) 2>/dev/null; break; fi
  done
  wait $pid 2>/dev/null; RC=$?
  WALL=$(python3 -c "import time; print(f'{time.time() - $t0:.1f}')")
  RSS=$(awk '/maximum resident/{print int($1/1048576)}' "$log" | tail -1); FOOT=$(awk '/peak memory footprint/{print int($1/1048576)}' "$log" | tail -1)
  [ -n "$why" ] && put "- $name: KILLED ($why)"; [ -z "$why" ] && [ $RC != 0 ] && put "- $name: exit $RC: $(grep -v '^ ' "$log" | tail -2 | tr '\n' ' ' | cut -c1-300)"
  return 0
}
stages() { grep '^kernels' "$RES/$1.log" | sed 's/ ms//g'; }
steps_ms() { stages "$1" | sed -E 's/.* steps ([0-9]+),.*/\1/'; }
vae_ms() { stages "$1" | sed -E 's/.*VAE ([0-9]+).*/\1/'; }
IPY="$ENG/.venv-img/bin/python"; GEN="$ENG/.venv-img/bin/mflux-generate-flux2"
psnr() { "$IPY" - "$1" "$2" <<'E'
import sys, numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
try:
    a, b = [np.asarray(Image.open(p).convert("RGB")).astype(np.float32) for p in sys.argv[1:3]]
    m = float(((a - b) ** 2).mean()); print("same pixels" if m == 0 else "%.1f dB" % (10 * np.log10(65025 / m)))
except Exception as e: print("no comparison (%s)" % type(e).__name__)
E
}
[ -x "$B" ] || die "no $B"; [ -x "$IPY" ] || die "no $IPY"
M="$W/model"; [ -d "$M/transformer" ] || die "no model at $M"; P="a red fox sitting in snow, album cover"
put "# Packed products, $(sysctl -n machdep.cpu.brand_string), $(date -u), load $(sysctl -n vm.loadavg), swap $(swap_mb) MB, free $(free_gb) GB, binary $(shasum -a 256 "$B" | cut -c1-12)"
"$B" flux "$M" "$P" --size 256 --steps 1 --gpu -o "$RES/warm.png" >/dev/null 2>&1   # the files into memory
put ""; put "## 512x512, 4 steps, seed 7 (ms)"; put "| product | stages | footprint MB | picture against the default |"; put "|---|---|---|---|"
best=999999999; G=""; i=0
# a stage that failed on the GPU was made on the CPU: its time says nothing
fell() { grep -q "on the CPU" "$RES/$1.log" && put "- $1 FELL BACK: $(grep "on the CPU" "$RES/$1.log" | cut -c1-600)"; }
while IFS= read -r g <&3; do
  i=$((i+1)); n="s$i"
  run $n 300 env ${g:+AIL_FLUX_GEMM="$g"} "$B" flux "$M" "$P" --seed 7 --size 512 --gpu --verbose -o "$RES/$n.png"
  [ "$RC" = 0 ] || continue
  fell $n && continue
  put "| ${g:-default} | $(stages $n) | $FOOT | $(psnr "$RES/$n.png" "$RES/s1.png") |"
  t=$(steps_ms $n); if [ -n "$g" ] && [ "$t" -lt "$best" ]; then best=$t; G="$g"; fi
done 3<<'E'

packed 512
packed 1024
packed 2048
packed 4096
packed 8192
packed 1024 h
packed 2048 h
packed 4096 h

E
[ -n "$G" ] || die "no packed run worked"
put ""; put "fastest packed: '$G'"
put ""; put "## Each kind of kernel, one job at a time, 1024x1024, 1 step"
for g in "" "$G"; do
  n="prof${g:+p}"; run $n 300 env ${g:+AIL_FLUX_GEMM="$g"} AIL_FLUX_PROF=gpu "$B" flux "$M" "$P" --seed 7 --size 1024 --steps 1 --gpu --verbose -o "$RES/$n.png"
  put "- ${g:-default}:"; grep "on the device" "$RES/$n.log" | tee -a "$OUT"
done
# the first step also loads the transformer's blocks
put ""; put "- a run's steps: $(grep '^\[flux\] step' "$RES/s1.log" | sed 's/^\[flux\] //' | tr '\n' ';')"
put ""; put "## 1024x1024, 4 steps, seed 7"; put "| product | wall s | footprint MB | stages (ms) | against the default |"; put "|---|---|---|---|---|"
for r in 1 2; do for g in "" "$G"; do
  n="r$r${g:+p}"; run $n 600 env ${g:+AIL_FLUX_GEMM="$g"} "$B" flux "$M" "$P" --seed 7 --size 1024 --gpu --verbose -o "$RES/$n.png"
  [ "$RC" = 0 ] || continue
  fell $n && continue
  put "| ${g:-default} $r | $WALL | $FOOT | $(stages $n) | $(psnr "$RES/$n.png" "$RES/r1.png") |"
done; done
put ""; put "done $(date -u), load $(sysctl -n vm.loadavg), swap $(swap_mb) MB, free $(free_gb) GB, results $RES"
