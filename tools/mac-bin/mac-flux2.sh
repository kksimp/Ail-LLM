#!/usr/bin/env bash
# Lane flux, one Mac job for the cover art: the image model and the upscaler of ail-llm on Metal against what the engine
# runs (mflux --low-ram, realesrgan-ncnn-vulkan). Replaces flux/mac-run.sh, flux-1222.sh and mac-gpu.sh PARTS=flux.
#   BIN=/path/to/ail-llm [OLD=/path/to/ail-llm of main 420bceb8] [PARTS="sweep race cover"] bash mac-flux.sh
#   sweep: `flux --gpu` at 512x512 once with each product and attention shape (about 5 min)
#   race:  1024x1024, 4 steps, seed 7, 3 rounds: mflux, then ail-llm with the sweep's fastest shapes; OLD once (about 20 min)
#   cover: `esrgan --gpu` on a 512x512 picture with each product and tile, then 3 rounds on a 1024x1024 one against
#          the engine's tool (about 8 min)
# Needs the image model on the internal disk: uses ~/ail-train-work/music-flux/model, or copies it there from the engine's
# folder (4.6 GB) if 14 GB would stay free, and never runs from the external drive. Downloads and deletes nothing.
# Runner's copy: mflux runs in a part of its own (PARTS=mflux, last), so a stop for its swap cannot take our rows with it.
# One process at a time; a run over 7 GB, over its time, or with 4 GB more swap than at the start is killed.
set -uo pipefail
B="${BIN:?set BIN}"; PARTS="${PARTS:-sweep race cover}"
W="$HOME/ail-train-work/music-flux"; mkdir -p "$W"; cd "$W" || exit 1
RES="$W/results-$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$RES"; OUT="$RES/result.md"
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
    [ $(( $(swap_mb) - s0 )) -gt 4096 ] && why="4 GB of swap"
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
# how much of the model starts off a multiple of 16 bytes
offs() { "$IPY" - "$M" <<'E'
import sys, json, struct, glob, os
o = []
for d in ("text_encoder", "transformer"):
    off = tot = 0
    for f in sorted(glob.glob(os.path.join(sys.argv[1], d, "*.safetensors"))):
        with open(f, "rb") as h:
            n = struct.unpack("<Q", h.read(8))[0]; hd = json.loads(h.read(n))
        for k, v in hd.items():
            if k == "__metadata__": continue
            a, b = v["data_offsets"]; tot += b - a; off += (b - a) if (8 + n + a) % 16 else 0
    o.append("%s %.2f GB, %.2f off 16 bytes" % (d, tot / 1e9, off / 1e9))
print("; ".join(o))
E
}
[ -x "$B" ] || die "no $B"; [ -x "$IPY" ] || die "no $IPY"
put "# Cover art, $(sysctl -n machdep.cpu.brand_string), GPU cores $(ioreg -rc AGXAccelerator 2>/dev/null | awk -F'= ' '/"gpu-core-count"/{print $2; exit}'), $(($(sysctl -n hw.memsize) / 1073741824)) GB, $(date -u), load $(sysctl -n vm.loadavg), swap $(swap_mb) MB, free $(free_gb) GB, binary $(shasum -a 256 "$B" | cut -c1-12)"

M="$W/model"; SRC="$ENG/models/image/flux2-klein-4b-q4"; P="a red fox sitting in snow, album cover"
if [[ " $PARTS " == *" sweep "* || " $PARTS " == *" race "* || " $PARTS " == *" mflux "* ]]; then
  if [ ! -d "$M/transformer" ]; then
    [ -d "$SRC" ] || die "no $SRC"
    need=$(du -sk "$SRC" | awk '{print int($1/1048576)+1}')
    [ $(( $(free_gb) - need )) -ge 14 ] || die "the model copy needs $need GB and 14 GB left free; $(free_gb) GB free"
    [ ! -e "$M.tmp" ] || die "$M.tmp is in the way (a copy that did not finish)"
    cp -R "$SRC" "$M.tmp" && mv "$M.tmp" "$M" || die "the copy failed"
  fi
  # A matrix off a multiple of 16 bytes is copied, not mapped: how much of the model that is.
  put "- $(offs)"
fi

GEMM=""; WINO=""; FLASH=""
if [[ " $PARTS " == *" sweep "* ]]; then
  put ""; put "## Sweep at 512x512, 4 steps, seed 7 (ms)"; put "| 4-bit product | attention | VAE product | stages | picture against the first |"; put "|---|---|---|---|---|"
  "$B" flux "$M" "$P" --size 256 --steps 1 --gpu -o "$RES/warm.png" >/dev/null 2>&1   # the files into memory
  bestg=999999999; bestf=999999999; bestv=999999999; i=0
  while IFS='|' read -r g f w <&3; do
    i=$((i+1)); n="s$i"
    run $n 600 env ${g:+AIL_FLUX_GEMM="$g"} ${f:+AIL_GPU_FLASH_MX="$f"} ${w:+AIL_WINO_MUL="$w"} "$B" flux "$M" "$P" --seed 7 --size 512 --gpu --verbose -o "$RES/$n.png"
    [ "$RC" = 0 ] || continue
    put "| ${g:-default} | ${f:-default} | ${w:-default} | $(stages $n) | $(psnr "$RES/$n.png" "$RES/s1.png") |"
    # a shape that changes the picture is not a candidate
    case "$(psnr "$RES/$n.png" "$RES/s1.png")" in same*) ;; [3-9][0-9].*) ;; *) put "  (not a candidate: the picture differs)"; continue ;; esac
    t=$(steps_ms $n); v=$(vae_ms $n)
    if [ -z "$f$w" ] && [ "$t" -lt "$bestg" ]; then bestg=$t; GEMM="$g"; fi
    if [ -z "$g$w" ] && [ "$t" -lt "$bestf" ]; then bestf=$t; FLASH="$f"; fi
    if [ -z "$g$f" ] && [ "$v" -lt "$bestv" ]; then bestv=$v; WINO="$w"; fi
  done 3<<'E'
||
32 64 32 nopf||
64 64 32 hmma||
64 64 32 hmma nopf wm1||
32 32 32 nopf||
u4f||
|32 1 4 nopf|
|16 1 8 kf qt nopf|
|32 2 4 nopf|
||64 32 16
||64 64 16
||64 32 32
||64 32 16 pf
||32 32 16
||64 64 16 wm1
||
E
  put ""; put "fastest: product '${GEMM:-default}', attention '${FLASH:-default}', VAE product '${WINO:-default}'"
fi
if [[ " $PARTS " == *" race "* ]]; then
  put ""; put "## 1024x1024, 4 steps, seed 7 (the engine's arguments)"; put "| run | wall s | max RSS MB | footprint MB | stages (ms) |"; put "|---|---|---|---|---|"
  for r in 1 2 3; do
    run ail$r 1200 env ${GEMM:+AIL_FLUX_GEMM="$GEMM"} ${FLASH:+AIL_GPU_FLASH_MX="$FLASH"} ${WINO:+AIL_WINO_MUL="$WINO"} AIL_FLUX_PROF=1 "$B" flux "$M" "$P" --seed 7 --gpu --verbose -o "$RES/ail$r.png"
    put "| ail-llm --gpu $r | $WALL | $RSS | $FOOT | $(stages ail$r) |"
  done
  put "- steps of the last: $(grep -E '^\[flux\]' "$RES/ail3.log" | sed 's/^\[flux\] //' | tr '\n' ';')"
  run noahead 1200 env AIL_FLUX_AHEAD=off ${GEMM:+AIL_FLUX_GEMM="$GEMM"} ${FLASH:+AIL_GPU_FLASH_MX="$FLASH"} ${WINO:+AIL_WINO_MUL="$WINO"} "$B" flux "$M" "$P" --seed 7 --gpu --verbose -o "$RES/noahead.png"
  put "| no read-ahead | $WALL | $RSS | $FOOT | $(stages noahead) |"
  if [ -x "${OLD:-}" ]; then
    run old 2400 "$OLD" flux "$M" "$P" --seed 7 --gpu --verbose -o "$RES/old.png"
    put "| main before this change | $WALL | $RSS | $FOOT | $(grep '^text encoder' "$RES/old.log") |"
  fi
  put "- picture: its own rounds: $(psnr "$RES/ail1.png" "$RES/ail3.png")"
fi
if [[ " $PARTS " == *" cover "* ]]; then
  put ""; put "## Upscaling by 4"
  par="$(find "$ENG" "$ENG/.." -maxdepth 6 -name realesrgan-x4plus.param 2>/dev/null | head -1)"; [ -n "$par" ] || die "no realesrgan-x4plus.param under the engine"
  E="$W/esrgan"; mkdir -p "$E"; for x in param bin; do [ -s "$E/realesrgan-x4plus.$x" ] || cp "${par%.param}.$x" "$E/"; done
  tool="$(find "$ENG" "$ENG/.." -maxdepth 6 -name realesrgan-ncnn-vulkan -type f 2>/dev/null | head -1)"
  big="$RES/ail1.png"; [ -s "$big" ] || big="$(ls -t "$W"/results-*/ail1.png 2>/dev/null | head -1)"; [ -s "$big" ] || die "no 1024x1024 picture yet: run the race part first"
  "$IPY" -c "import sys; from PIL import Image; Image.open(sys.argv[1]).convert('RGB').resize((512, 512), 3).save(sys.argv[2])" "$big" "$RES/half.png"
  X="$E/realesrgan-x4plus"
  up() { # name tile product in
    run "$1" 900 env ${3:+AIL_WINO_MUL="$3"} "$B" esrgan "$X" "$4" "$RES/$1.png" --gpu --stored --verbose --tile "$2"; }
  tiles() { awk '/^esrgan: tile/{for(i=1;i<=NF;i++) if($i=="in") s+=$(i+1)} END{print s+0}' "$RES/$1.log"; }
  AIL_ESRGAN_PROF=gpu "$B" esrgan "$X" "$RES/half.png" "$RES/prof.png" --gpu --stored --tile 256 2>&1 | grep eg_ | tail -4 | tee -a "$OUT"
  put ""; put "| product | tile | tiles ms, 512x512 | wall s | footprint MB | against the first |"; put "|---|---|---|---|---|---|"
  best=999999999; EW=""; ET=200; i=0
  while IFS='|' read -r w t <&3; do
    i=$((i+1)); [ "$w" = BEST ] && w="$EW"; up e$i "$t" "$w" "$RES/half.png"; [ "$RC" = 0 ] || continue
    k=$(tiles e$i); put "| ${w:-plain} | $t | $k | $WALL | $FOOT | $(psnr "$RES/e$i.png" "$RES/e1.png") |"
    case "$(psnr "$RES/e$i.png" "$RES/e1.png")" in same*) ;; [4-9][0-9].*) ;; *) put "  (not a candidate: the picture differs)"; continue ;; esac
    if [ "$k" -lt "$best" ]; then best=$k; EW="$w"; ET=$t; fi
  done 3<<'E'
|200
|200
64 32 16|200
64 32 32|200
64 64 16|200
32 32 16|200
64 32 16 pf|200
64 32 16 wm1|200
BEST|256
BEST|512
E
  put ""; put "fastest: product '${EW:-plain}', tile $ET"; put ""; put "| 1024x1024 | wall s | footprint MB | loaded, tiles |"; put "|---|---|---|---|"
  for r in 1 2 3; do
    if [ -n "$tool" ]; then run ncnn$r 900 "$tool" -i "$big" -o "$RES/ncnn$r.png" -n realesrgan-x4plus -s 4 -m "$(dirname "$par")"; put "| engine's tool $r | $WALL | $FOOT | |"; fi
    up plain$r 200 "" "$big"; put "| ail-llm, as main $r | $WALL | $FOOT | $(grep -o 'loaded in.*' "$RES/plain$r.log"), $(tiles plain$r) ms |"
    up fast$r "$ET" "$EW" "$big"; put "| ail-llm, fastest $r | $WALL | $FOOT | $(grep -o 'loaded in.*' "$RES/fast$r.log"), $(tiles fast$r) ms |"
  done
  put "- fastest against main's $(psnr "$RES/fast1.png" "$RES/plain1.png"), against the tool $(psnr "$RES/fast1.png" "$RES/ncnn1.png")"
fi
if [[ " $PARTS " == *" mflux "* ]]; then
  put ""; put "## mflux, 1024x1024, 4 steps, seed 7 (the engine's arguments)"; put "| run | wall s | max RSS MB | footprint MB | swap MB after |"; put "|---|---|---|---|---|"
  ours="$RES/ail1.png"; [ -s "$ours" ] || ours="$(ls -t "$W"/results-*/ail1.png 2>/dev/null | head -1)"
  for r in 1 2 3; do
    run mflux$r 1200 "$GEN" --model "$M" --base-model flux2-klein-4b --prompt "$P" --steps 4 --guidance 1.0 --width 1024 --height 1024 --seed 7 --low-ram --output "$RES/mflux$r.png"
    put "| mflux $r | $WALL | $RSS | $FOOT | $(swap_mb) |"
  done
  put "- picture: ail-llm against mflux $(psnr "$ours" "$RES/mflux1.png"); mflux's own rounds: $(psnr "$RES/mflux1.png" "$RES/mflux3.png")"
fi
put ""; put "done $(date -u), load $(sysctl -n vm.loadavg), swap $(swap_mb) MB, free $(free_gb) GB, results $RES"
