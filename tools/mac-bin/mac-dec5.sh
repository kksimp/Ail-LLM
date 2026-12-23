#!/usr/bin/env bash
# Lane whisper-enc, round 2: `whisper --gpu` on the M2 with this branch's three changes, each alone and together, against the same
# binary with all three off. The changes: matrix kernels of our own (M), guesses of the next words checked in one pass (D) and the
# GPU going on while the CPU checks its last word (A). The bar: the same words as with all off, no time more than
# one step of 0.02 s away; the lines say how many moved.
#   xz -dk ail-llm-mac21.xz; chmod +x ail-llm-mac21
#   macshare run --project ail-llm --purpose "Whisper round 2" --cpu 4 --mem 4200 --minutes 15 --gpu --quiet -- \
#       env BIN=$PWD/ail-llm-mac21 bash mac-dec5.sh
# MUL="4,32x32 4,32x32p": the kernel shapes to try (rows a group for a few words, then tokens x rows for the encoder; 0: off; with p
# the encoder's matrices are packed in memory first, 1.2 GB more).
# Uses the earlier rounds' model copy and clips. Builds, installs, downloads and deletes nothing. The last line says PASS or FAIL.
set -uo pipefail
WORK="${WORK:-$HOME/ail-train-work/whisper-gpu}"
mkdir -p "$WORK"; cd "$WORK" || exit 1
STAMP="$(date -u +%Y%m%dT%H%MZ)"
RES="$WORK/results-$STAMP"; mkdir -p "$RES"
OUT="$RES/result.md"; : > "$OUT"
put() { echo "$*" | tee -a "$OUT"; }
die() { put "FAIL: $*"; echo "result: $OUT"; exit 1; }
free_gb() { df -Pk "$WORK" | awk 'NR==2{print int($4/1048576)}'; }
[ "$(uname)" = Darwin ] || die "this is for the Mac"
[ "$(free_gb)" -ge 10 ] || die "only $(free_gb) GB of disk free, 10 needed"
if pgrep -x Discord >/dev/null; then die "Discord is open: no heavy work now, run this later"; fi
BIN="${BIN:?the ail-llm to run}"
[ -x "$BIN" ] || die "no build at $BIN"
put "# whisper --gpu round 2, $(date -u +%Y-%m-%dT%H:%MZ), $(sysctl -n machdep.cpu.brand_string)"
put "binary $BIN, sha256 $(shasum -a 256 "$BIN" | cut -c1-12), $(free_gb) GB of disk free"

# Words and times of two JSON results: identical, or how they differ. Exit 0 when identical.
cat > "$RES/cmp.py" <<'PY'
import difflib, json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
def words(d): return [(w[0].strip(), w[1], w[2], w[3]) for s in d["segments"] for w in s["words"]]
wa, wb = words(a), words(b)
m = difflib.SequenceMatcher(a=[w[0] for w in wa], b=[w[0] for w in wb], autojunk=False).get_matching_blocks()
pairs = [(wa[x.a + k], wb[x.b + k]) for x in m for k in range(x.size)]
dt = [max(abs(p[1] - q[1]), abs(p[2] - q[2])) for p, q in pairs]
pr = [abs(p[3] - q[3]) for p, q in pairs]
same = len(wa) == len(wb) == len(pairs) and len(wa) > 0
ident = same and all(d < 1e-6 for d in dt)
print(f"  {sys.argv[3]}: words {len(wa)} and {len(wb)}, {len(pairs)} the same; times equal {sum(d < 1e-6 for d in dt)}/{len(dt)}, "
      f"largest difference {max(dt, default=0):.2f} s; probability {max(pr, default=0):.1e}{' [same words and times]' if ident else ''}")
# A time may move by one step of 0.02 s (the GPU's sums are rounded in another order); the line above says how many did.
sys.exit(0 if same and max(dt) < 0.0201 else 1)
PY
WARGS=(--words --json --hallucination-silence 2.0)
music="$HOME/Documents/Projects/music"
[ -d "$music/engine" ] || music="/Volumes/MacApkDrive/MovedFromMac/Users/macintosh/Documents/Projects/music"
PY="$music/engine/.venv-llm/bin/python"
[ -x "$PY" ] || die "no engine .venv-llm python under $music/engine"
# The model on the internal disk: an earlier job's copy, else one copy.
M="$HOME/ail-train-work/whisper-mac/model"
if [ ! -s "$M/weights.safetensors" ] || [ ! -s "$M/config.json" ]; then
  src=""
  for d in "$music/engine/models"/*whisper* "$music/engine/models"/*/*whisper* \
           "$HOME/.cache/huggingface/hub"/models--mlx-community--whisper-large-v3-turbo/snapshots/*; do
    if [ -f "$d/weights.safetensors" ] && [ -f "$d/config.json" ]; then src="$d"; break; fi
  done
  [ -n "$src" ] || die "no MLX speech model found"
  [ "$(free_gb)" -ge 14 ] || die "under 14 GB free: not copying the model"
  mkdir -p "$M"; cp -L "$src/config.json" "$src/weights.safetensors" "$M/" || die "copying the model"
fi
TIK="$("$PY" -c 'import mlx_whisper, os; print(os.path.join(os.path.dirname(mlx_whisper.__file__), "assets", "multilingual.tiktoken"))')"
[ -s "$TIK" ] || die "no multilingual.tiktoken in mlx_whisper"
A="$WORK/audio"; mkdir -p "$A"
if [ ! -s "$A/speech.wav" ]; then
  say -o "$A/speech.aiff" "Ask not what your country can do for you. The lookout signalled the three master from Smyrna, Trieste and Naples. Go tell it on the mountain, over the hills and everywhere. Deck the halls with boughs of holly. Twelve drummers drumming, eleven pipers piping, ten lords a leaping." \
    && afconvert -f WAVE -d LEI16@16000 -c 1 "$A/speech.aiff" "$A/speech.wav" || die "making the speech clip"
fi
if [ ! -s "$A/song.wav" ]; then
  song="$(find "$music/engine/outputs" "$music/outputs" -name '*.wav' -size +2M 2>/dev/null | head -1)"
  if [ -n "$song" ] && afconvert -f WAVE -d LEI16@16000 -c 1 "$song" "$A/full.wav"; then
    "$PY" - "$A/full.wav" "$A/song.wav" <<'PY'
import sys, wave
r = wave.open(sys.argv[1]); o = wave.open(sys.argv[2], "wb"); o.setparams(r.getparams())
o.writeframes(r.readframes(min(r.getnframes(), 90 * r.getframerate()))); o.close()
PY
  fi
fi
clips="speech"; [ -s "$A/song.wav" ] && clips="speech song"
now() { "$PY" -c 'import time; print(int(time.time() * 1000))'; }
load() { sysctl -n vm.loadavg | awk '{print $2}'; }
# one LABEL NAME LIMIT_MB command...: stdout to NAME.json, stderr to NAME.err; one line with the wall time and peak memory.
one() {
  local lab="$1" nm="$2" mb="$3" t0 t1 l rc; shift 3
  l="$(load)"; t0="$(now)"
  /usr/bin/time -l "$@" > "$RES/$nm.json" 2> "$RES/$nm.err" & local pid=$!
  # The watchdog follows the program under `time`, by its parent, never by a command line.
  local r c st=$SECONDS
  while kill -0 "$pid" 2>/dev/null; do
    c="$(pgrep -P "$pid" | head -1)"
    r=0; [ -n "$c" ] && r=$(ps -o rss= -p "$c" 2>/dev/null | awk '{print int($1/1024)}'); r="${r:-0}"
    if [ "$r" -gt "$mb" ] || [ $((SECONDS - st)) -gt 1200 ]; then [ -n "$c" ] && kill -9 "$c"; put "  $lab: stopped at $r MB"; fi
    sleep 0.2
  done
  wait "$pid"; rc=$?
  t1="$(now)"
  put "- $lab: $((t1 - t0)) ms wall, peak footprint $(awk '/peak memory footprint/{print int($1/1048576)}' "$RES/$nm.err") MB, max RSS $(awk '/maximum resident/{print int($1/1048576)}' "$RES/$nm.err") MB, load before $l$([ "$rc" = 0 ] || echo ", exit $rc")"
  grep -E '^whisper|^mlx-whisper' "$RES/$nm.err" | sed 's/^/    /' | tee -a "$OUT"
  return "$rc"
}
bad=0
MUL="${MUL:-4,32x32 4,32x32p}"
first="${MUL%% *}"
# run LABEL NAME CLIP MUL DRAFT AHEAD extra...
run() {
  local lab="$1" nm="$2" c="$3"
  export AIL_LLM_WHISPER_PROF=1 AIL_LLM_WHISPER_GPU_MUL="$4" AIL_LLM_WHISPER_DRAFT="$5" AIL_LLM_WHISPER_AHEAD="$6"; shift 6
  one "$lab" "$nm" 6500 "$BIN" whisper "$M" "$A/$c.wav" --vocab "$TIK" "${WARGS[@]}" --gpu "$@" || bad=1
  grep -q 'on the CPU' "$RES/$nm.err" && { put "  something fell back to the CPU in $nm"; bad=1; }
}
same() { "$PY" "$RES/cmp.py" "$RES/$1.json" "$RES/$2.json" "$3" | tee -a "$OUT"; [ "${PIPESTATUS[0]}" = 0 ] || bad=1; }
[ -s "$A/song.wav" ] || die "no song clip in $A"
for mode in "no previous text, as Lyric Studio runs it:nc:--no-condition" "with the previous text:pt:"; do
  IFS=: read -r title t flag <<< "$mode"
  for c in song speech; do
    [ "$c" = speech ] && [ "$t" = nc ] && continue
    put ""; put "## $c, $title"
    rounds=3; [ "$c" = speech ] && rounds=1
    for r in $(seq "$rounds"); do
      # shellcheck disable=SC2086
      { run "all off, run $r" "$t-$c-off-$r" "$c" 0 0 0 $flag
        run "all on, run $r" "$t-$c-on-$r" "$c" "$first" 7 1 $flag
        same "$t-$c-on-$r" "$t-$c-off-$r" "on against off"; }
    done
    [ "$c" = speech ] && continue
    # shellcheck disable=SC2086
    { run "guesses only" "$t-$c-d" "$c" 0 7 0 $flag; same "$t-$c-d" "$t-$c-off-1" "guesses against off"
      run "GPU ahead only" "$t-$c-a" "$c" 0 0 1 $flag; same "$t-$c-a" "$t-$c-off-1" "GPU ahead against off"
      for m in $MUL; do run "kernels $m only" "$t-$c-m$m" "$c" "$m" 0 0 $flag; same "$t-$c-m$m" "$t-$c-off-1" "kernels $m against off"; done; }
  done
done
put ""; [ "$bad" = 0 ] && put "PASS" || put "FAIL: see above"
echo "result: $OUT"
exit "$bad"
