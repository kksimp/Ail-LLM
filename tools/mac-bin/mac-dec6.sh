#!/usr/bin/env bash
# Lane whisper-enc, round 3: `whisper --gpu` on the M2 as pull request 687 ships it (guesses of repeated words and the GPU going on while
# the CPU checks), against the same binary with both off: the same words, no time more than one step of 0.02 s away. That is the verdict.
# Then, outside the verdict, the kernels that are still opt-in: products of a few words at a time, and the encoder's matrices packed
# in memory (1.2 GB more), on 90 s and on up to 200 s of a song, and with six seeds, since a window at temperature 1.0 is drawn at random.
#   xz -dk ail-llm-mac24.xz; chmod +x ail-llm-mac24
#   macshare run --project ail-llm --purpose "Whisper round 3" --cpu 4 --mem 4200 --minutes 25 --gpu --quiet -- \
#       env BIN=$PWD/ail-llm-mac24 bash mac-dec6.sh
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
put "# whisper --gpu round 3, $(date -u +%Y-%m-%dT%H:%MZ), $(sysctl -n machdep.cpu.brand_string)"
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
# run LABEL NAME CLIP MUL DRAFT AHEAD extra... ("-": as shipped)
run() {
  local lab="$1" nm="$2" c="$3"
  export AIL_LLM_WHISPER_PROF=1; unset AIL_LLM_WHISPER_GPU_MUL AIL_LLM_WHISPER_DRAFT AIL_LLM_WHISPER_AHEAD
  [ "$4" = - ] || export AIL_LLM_WHISPER_GPU_MUL="$4"
  [ "$5" = - ] || export AIL_LLM_WHISPER_DRAFT="$5"
  [ "$6" = - ] || export AIL_LLM_WHISPER_AHEAD="$6"
  shift 6
  one "$lab" "$nm" 6500 "$BIN" whisper "$M" "$A/$c.wav" --vocab "$TIK" "${WARGS[@]}" --gpu "$@" || bad=1
  grep -q 'on the CPU' "$RES/$nm.err" && { put "  something fell back to the CPU in $nm"; bad=1; }
}
same() { "$PY" "$RES/cmp.py" "$RES/$1.json" "$RES/$2.json" "$3" | tee -a "$OUT"; [ "${PIPESTATUS[0]}" = 0 ] || bad=1; }
look() { "$PY" "$RES/cmp.py" "$RES/$1.json" "$RES/$2.json" "$3 (not in the verdict)" | tee -a "$OUT"; }
[ -s "$A/song.wav" ] || die "no song clip in $A"
if [ ! -s "$A/long.wav" ]; then
  "$PY" - "$A" "$music" <<'PY' || put "no longer clip: $?"
import glob, os, subprocess, sys, wave
A, music = sys.argv[1:3]
def secs(p):
    with wave.open(p) as r: return r.getnframes() / r.getframerate()
src = A + "/full.wav" if os.path.exists(A + "/full.wav") and secs(A + "/full.wav") >= 150 else None
if src is None:
    # The first song of the engine's outputs of 150 s or more.
    for p in sorted(glob.glob(music + "/engine/outputs/**/*.wav", recursive=True) + glob.glob(music + "/outputs/**/*.wav", recursive=True)):
        try:
            if secs(p) < 150: continue
        except Exception: continue
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", p, A + "/full-long.wav"], check=True)
        src = A + "/full-long.wav"
        break
if src is None: sys.exit("no song of 150 s")
r = wave.open(src); o = wave.open(A + "/long.wav", "wb"); o.setparams(r.getparams())
o.writeframes(r.readframes(min(r.getnframes(), 200 * r.getframerate()))); o.close()
PY
fi
clips=song; [ -s "$A/long.wav" ] && clips="song long"
for c in $clips; do
  put ""; put "## $c, no previous text, as Lyric Studio runs it"
  for r in 1 2 3; do
    run "both off, run $r" "nc-$c-off-$r" "$c" - 0 0 --no-condition
    run "as shipped, run $r" "nc-$c-on-$r" "$c" - - - --no-condition
    same "nc-$c-on-$r" "nc-$c-off-$r" "as shipped against off"
    run "with 2,0, run $r" "nc-$c-few-$r" "$c" 2,0 - - --no-condition
    run "with 2,32x32p, run $r" "nc-$c-pk-$r" "$c" 2,32x32p - - --no-condition
    [ "$r" = 1 ] && { look "nc-$c-few-1" "nc-$c-off-1" "2,0 against off"; look "nc-$c-pk-1" "nc-$c-off-1" "2,32x32p against off"; }
  done
done
put ""; put "## song, with the previous text"
run "both off" pt-off song - 0 0; run "as shipped" pt-on song - - -; same pt-on pt-off "as shipped against off"
run "with 2,32x32p" pt-pk song 2,32x32p - -; look pt-pk pt-off "2,32x32p against off"
put ""; put "## speech, with the previous text"
run "both off" sp-off speech - 0 0; run "as shipped" sp-on speech - - -; same sp-on sp-off "as shipped against off"
put ""; put "## song, no previous text, six seeds: as shipped, and with 2,32x32p (not in the verdict)"
for sd in 1 2 3 4 5 6; do
  run "seed $sd, as shipped" "sd-on-$sd" song - - - --no-condition --seed "$sd"
  run "seed $sd, 2,32x32p" "sd-pk-$sd" song 2,32x32p - - --no-condition --seed "$sd"
done
"$PY" - "$RES" <<'PY' | tee -a "$OUT"
import json, statistics, sys
tot = {}
for k in ("on", "pk"):
    for s in range(1, 7):
        d = json.load(open(f"{sys.argv[1]}/sd-{k}-{s}.json"))
        w = [x for g in d["segments"] for x in g["words"]]
        t = [g for g in d["segments"] if g["temperature"] > 0.5]
        lp = statistics.mean(g["avg_logprob"] for g in t) if t else 0.0
        end = max((x[2] for x in w), default=0)
        tot.setdefault(k, []).append((len(w), lp, end))
        print(f"  {k} seed {s}: {len(w)} words, the last ends at {end:.2f} s; {len(t)} segments above temperature 0.5, mean log probability {lp:.3f}")
for k, v in tot.items():
    print(f"  {k}, mean of the seeds: {statistics.mean(x[0] for x in v):.1f} words, last end {statistics.mean(x[2] for x in v):.2f} s, log probability {statistics.mean(x[1] for x in v):.3f}")
PY
put ""; [ "$bad" = 0 ] && put "PASS" || put "FAIL: see above"
echo "result: $OUT"
exit "$bad"
