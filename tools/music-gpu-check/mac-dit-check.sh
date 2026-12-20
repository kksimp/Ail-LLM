#!/usr/bin/env bash
# Lane mac-gpu-check, Mac job 2: is the whole-step GPU DiT (Ail-LLM PR 498) the same model as the CPU DiT, and where
# does its time go? Same inputs for all (acestep.cpp's own --dump of a 30 s turbo request, its noise included):
#  1. one step, exact mode: ail-llm GPU vs ail-llm CPU velocity (about 50 dB on a software GPU)
#  2. 8 steps, default mode: x0 of ail-llm GPU, ail-llm CPU and acestep.cpp Metal against each other
#  3. GPU DiT time with product tiles 16/32/64, half weight tiles, and with the products or the attention skipped
# Quiet-Mac rules, 10 GB floor and a 6 GB / time watchdog built in (helpers as mac-gpu.sh). Needs the model links
# mac-gpu.sh made in ~/ail-train-work/mac-gpu-check/models. Prints text only.
set -uo pipefail
BRANCH="${1:-${BRANCH:-claude/project-thread-yafo5g}}"
music="$HOME/Documents/Projects/music"
[ -d "$music/engine" ] || music="/Volumes/MacApkDrive/MovedFromMac/Users/macintosh/Documents/Projects/music"
ENGINE="$music/engine"
W="$HOME/ail-train-work/mac-gpu-check"; mkdir -p "$W"; cd "$W"
STAMP="$(date -u +%Y%m%dT%H%MZ)"
RES="$W/dit-$STAMP"; mkdir -p "$RES"
OUT="$RES/result.md"
put() { echo "$*" | tee -a "$OUT"; }
log() { echo "[$(date -u +%H:%M:%S)] $*" >&2; }

# ---- guards ----
free_gb() { df -g "$HOME" | awk 'NR==2{print $4}'; }
quiet() {
  local waited=0
  while pgrep -f mac-gate >/dev/null 2>&1 || [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -ge 3 ]; do
    [ $((waited % 600)) -eq 0 ] && log "waiting for a quiet Mac (load $(sysctl -n vm.loadavg))"
    sleep 30; waited=$((waited + 30))
  done
  if [ "$(free_gb)" -lt 10 ]; then put "STOP: under 10 GB free disk ($(free_gb) GB)"; exit 1; fi
}
tree_rss_kb() { # total RSS (KB) of pid and its descendants
  local pids="$1" all="$1" next
  while [ -n "$pids" ]; do
    next="$(for p in $pids; do pgrep -P "$p"; done | tr '\n' ' ')"
    all="$all $next"; pids="$(echo $next)"
  done
  ps -o rss= -p "$(echo $all | tr ' ' ',')" 2>/dev/null | awk '{s+=$1} END{print s+0}'
}
# timed LABEL LIMIT_S LOG cmd...: runs under /usr/bin/time -l with the watchdog; prints one line.
timed() {
  local label="$1" limit="$2" lf="$3"; shift 3
  quiet
  local t0; t0=$(python3 -c 'import time; print(time.time())')
  /usr/bin/time -l "$@" >"$lf" 2>&1 &
  local pid=$! peak=0 r killed=""
  while kill -0 "$pid" 2>/dev/null; do
    sleep 3
    r=$(tree_rss_kb "$pid"); [ "$r" -gt "$peak" ] && peak=$r
    if [ "$r" -gt $((6 * 1024 * 1024)) ]; then killed="over 6 GB"; fi
    if [ $(( $(date +%s) - ${t0%.*} )) -gt "$limit" ]; then killed="past ${limit} s"; fi
    if [ -n "$killed" ]; then pkill -9 -P "$pid" 2>/dev/null; kill -9 "$pid" 2>/dev/null; break; fi
  done
  wait "$pid" 2>/dev/null; local rc=$?
  local wall; wall=$(python3 -c "import time; print(f'{time.time() - $t0:.1f}')")
  local mx fp
  mx=$(awk '/maximum resident/{print int($1/1048576)}' "$lf" | tail -1)
  fp=$(awk '/peak memory footprint/{print int($1/1048576)}' "$lf" | tail -1)
  if [ -n "$killed" ]; then put "- $label: KILLED ($killed), watchdog peak $((peak / 1024)) MB"
  else put "- $label: ${wall} s wall, max RSS ${mx:-?} MB, peak footprint ${fp:-?} MB$([ "$rc" -ne 0 ] && echo " (exit $rc)")"; fi
}

# A python with numpy (engine venvs have it).
cmp() { # label a b  (acestep.cpp dump format)
  python3 - "$@" <<'PY' | tee -a "$OUT"
import sys, struct, math
def load(p):
    b = open(p, 'rb').read(); nd = struct.unpack('<i', b[:4])[0]; n = len(b) // 4 - 1 - nd
    return struct.unpack('<%df' % n, b[4 + 4 * nd:])
try:
    a, b = load(sys.argv[2]), load(sys.argv[3])
    e = sum((x - y) ** 2 for x, y in zip(a, b)); s = sum(y * y for y in b)
    print('  %s: SNR %.1f dB, max abs %.3g' % (sys.argv[1], 10 * math.log10(s / max(e, 1e-30)), max(abs(x - y) for x, y in zip(a, b))))
except Exception as ex:
    print('  %s: no comparison (%s)' % (sys.argv[1], ex))
PY
}

if [ ! -d Ail-LLM/.git ]; then git clone -q https://github.com/kksimp/Ail-LLM; fi
git -C Ail-LLM fetch -q origin "$BRANCH" && git -C Ail-LLM checkout -q -B lane FETCH_HEAD
log "building ail-llm $(git -C Ail-LLM rev-parse --short HEAD)"
(cd Ail-LLM && ./run.sh build) >"$RES/build.log" 2>&1 || { tail -20 "$RES/build.log"; echo "ail-llm build failed"; exit 1; }
LLM="$W/Ail-LLM/build/ail-llm"
SYNTH="$(find "$ENGINE/acestep.cpp" -type f -name ace-synth -perm -u+x 2>/dev/null | head -1)"
MOD="$W/models"
DIT="$MOD/acestep-v15-turbo-Q8_0.gguf"
put "# mac-gpu-check DiT check, $(hostname -s), $(date -u)"
put "ail-llm $BRANCH @ $(git -C Ail-LLM rev-parse --short HEAD) (AIL $(cut -c1-9 Ail-LLM/.ail-version)); free disk $(free_gb) GB"
if [ ! -e "$DIT" ] || [ -z "$SYNTH" ]; then put "missing $DIT or ace-synth (mac-gpu.sh links the models)"; exit 1; fi

# acestep.cpp's dump of a 30 s turbo song (text only, seed 42): the inputs, its noise and its own x0.
D="$RES/dump"; mkdir -p "$D"
cat > "$RES/req.json" <<J
{"synth_model": "acestep-v15-turbo-Q8_0.gguf", "caption": "Upbeat indie pop with bright electric guitars, punchy drums and a catchy female vocal",
 "lyrics": "[verse]\nWalking down the open road\nSunlight on my face\n[chorus]\nWe are running free tonight\nNothing in our way",
 "bpm": 120, "duration": 30, "keyscale": "G major", "timesignature": "4", "vocal_language": "en",
 "inference_steps": 8, "guidance_scale": 1.0, "shift": 3.0, "seed": 42, "output_format": "wav16"}
J
quiet
"$SYNTH" --models "$MOD" --request "$RES/req.json" --dump "$D" --vae-chunk 256 --vae-overlap 32 >"$RES/ace.log" 2>&1
for f in enc_hidden context noise dit_x0; do
  [ -f "$D/$f.bin" ] || { put "acestep.cpp dump has no $f.bin: $(ls "$D" | tr '\n' ' ')"; exit 1; }
done
put "acestep.cpp Metal: $(grep -E 'DiT-Generate\] Total' "$RES/ace.log" | tail -1)"
find "$RES" -name '*.wav' -delete

dit() { # label outdir env-assignment-or-- args...
  local lab="$1" od="$2" ev="$3"; shift 3
  timed "$lab" 1800 "$od.log" env $ev "$LLM" ace-dit "$DIT" "$D" "$od" "$@"
  put "    $(grep -E 'whole step|\] [0-9]+ frames|failed|products only' "$od.log" | tr '\n' ' ' | cut -c1-300)"
}

put ""; put "## 1. One step, exact mode"
dit "CPU exact 1 step" "$RES/ce1" "AIL_ACE_NONE=1" --exact --steps 1
dit "GPU exact 1 step" "$RES/ge1" "AIL_ACE_NONE=1" --exact --steps 1 --gpu
cmp "step-0 velocity, GPU vs CPU (exact)" "$RES/ge1/dit_step0_vt.bin" "$RES/ce1/dit_step0_vt.bin"

put ""; put "## 2. Eight steps, default mode"
dit "CPU 8 steps" "$RES/c8" "AIL_ACE_NONE=1"
dit "GPU 8 steps" "$RES/g8" "AIL_ACE_NONE=1" --gpu
cmp "step-0 velocity GPU vs CPU (default)" "$RES/g8/dit_step0_vt.bin" "$RES/c8/dit_step0_vt.bin"
cmp "x0 GPU vs CPU" "$RES/g8/dit_x0.bin" "$RES/c8/dit_x0.bin"
cmp "x0 CPU vs acestep.cpp Metal" "$RES/c8/dit_x0.bin" "$D/dit_x0.bin"
cmp "x0 GPU vs acestep.cpp Metal" "$RES/g8/dit_x0.bin" "$D/dit_x0.bin"

put ""; put "## 3. Where the GPU DiT's time goes (8 steps; the frames line gives the DiT alone in ms)"
for v in AIL_ACE_GPU_BT=16 AIL_ACE_GPU_BT=64 AIL_ACE_GPU_HALFW=1 AIL_ACE_GPU_SKIP=mm AIL_ACE_GPU_SKIP=attn AIL_ACE_GPU_BT=32; do
  dit "GPU $v" "$RES/s-$v" "$v" --gpu
done
cmp "x0 BT=64 vs BT=32" "$RES/s-AIL_ACE_GPU_BT=64/dit_x0.bin" "$RES/g8/dit_x0.bin"
cmp "x0 HALFW=1 vs default" "$RES/s-AIL_ACE_GPU_HALFW=1/dit_x0.bin" "$RES/g8/dit_x0.bin"
find "$RES" -name 'dit_step*_xt.bin' -delete
put ""; put "done $(date -u); logs in $RES"
echo; cat "$OUT"
