#!/usr/bin/env bash
# Lane whisper-enc: `whisper --gpu` with the decoder on the GPU too, checked and timed, half-precision and
# single-precision products. One script for two machines:
#   Linux (ail-linux, under a VM lease): bash whisper-gpu.sh
#       build, tests, parcheck, downloads, then one window on a software Vulkan device against our own CPU encoder. No
#       timings. In slots: PART=build, then PART=tests, PART=parcheck, PART=fetch, PART=check, one a run, in that order.
#   macOS, two bookings: BUILD_ONLY=1 bash whisper-gpu.sh    (the build; not quiet)
#                        BIN=/path/ail-llm SKIP_BUILD=1 bash ...    (a cross-built binary; no build booking needed)
#                        SKIP_BUILD=1 bash whisper-gpu.sh    (GPU, quiet: words against our CPU path, times against mlx-whisper)
# The bar: the same words and the same word times as our CPU path. The last line of the result says PASS or FAIL.
# Deletes nothing. Text output only; the result file's path is printed at the end.
set -uo pipefail
BRANCH="${BRANCH:-claude/project-thread-vwowmo}"
WORK="${WORK:-$HOME/ail-train-work/whisper-gpu}"
mkdir -p "$WORK"; cd "$WORK" || exit 1
PART="${PART:-all}"
case "$PART" in all|build|tests|parcheck|fetch|check) ;; *) echo "FAIL: PART=$PART is not a part"; exit 2 ;; esac
want() { [ "$PART" = all ] || [ "$PART" = "$1" ]; }
[ "$PART" = build ] && BUILD_ONLY=1
[ "$PART" = all ] || [ "$PART" = build ] || SKIP_BUILD=1
OS="$(uname -s)"
STAMP="$(date -u +%Y%m%dT%H%MZ)"
RES="$WORK/results-$STAMP"; mkdir -p "$RES"
OUT="$RES/result.md"; : > "$OUT"
put() { echo "$*" | tee -a "$OUT"; }
die() { put "FAIL: $*"; echo "result: $OUT"; exit 1; }

free_gb() { df -Pk "$WORK" | awk 'NR==2{print int($4/1048576)}'; }
[ "$(free_gb)" -ge 10 ] || die "only $(free_gb) GB of disk free, 10 needed"
if [ "$OS" = Darwin ] && pgrep -x Discord >/dev/null; then die "Discord is open: no heavy work now, run this later"; fi

# Runs a command with a memory limit (MB) and a time limit (s) on that process alone; peak in PEAK.
PEAK=0
guarded() { # LIMIT_MB LIMIT_S command...
  local mb="$1" s="$2" t0=$SECONDS r pid
  shift 2
  "$@" & pid=$!
  PEAK=0
  while kill -0 "$pid" 2>/dev/null; do
    r=$(ps -o rss= -p "$pid" 2>/dev/null | awk '{print int($1/1024)}'); r="${r:-0}"
    [ "$r" -gt "$PEAK" ] && PEAK=$r
    if [ "$r" -gt "$mb" ] || [ $((SECONDS - t0)) -gt "$s" ]; then
      kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
      put "  stopped: $r MB after $((SECONDS - t0)) s (limits $mb MB, $s s)"; return 137
    fi
    sleep 1
  done
  wait "$pid"
}

# ---- build ----
if [ -z "${SKIP_BUILD:-}" ]; then
  [ -d Ail-LLM/.git ] || git clone -q https://github.com/kksimp/Ail-LLM || die "clone"
  git -C Ail-LLM fetch -q origin "$BRANCH" && git -C Ail-LLM checkout -q -f --detach FETCH_HEAD || die "fetch $BRANCH"
  echo "building $(git -C Ail-LLM rev-parse --short HEAD)" >&2
  (cd Ail-LLM && ./run.sh build) > "$RES/build.log" 2>&1 || { tail -40 "$RES/build.log" | tee -a "$OUT"; die "the build"; }
fi
BIN="${BIN:-$WORK/Ail-LLM/build/ail-llm}"
[ -x "$BIN" ] || die "no build at $BIN"
put "# whisper --gpu, $(uname -sm), $(date -u +%Y-%m-%dT%H:%MZ)"
put "binary $BIN, sha256 $( (sha256sum "$BIN" 2>/dev/null || shasum -a 256 "$BIN") | cut -c1-12)"
[ -d Ail-LLM ] && put "Ail-LLM $(git -C Ail-LLM rev-parse --short=10 HEAD), AIL $(cut -c1-9 Ail-LLM/.ail-version), $(free_gb) GB of disk free"
if [ -n "${BUILD_ONLY:-}" ]; then put "PASS (build)"; echo "result: $OUT"; exit 0; fi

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
sys.exit(0 if ident else 1)
PY
WARGS=(--words --json --hallucination-silence 2.0)

# ---- Linux: the software Vulkan check ----
if [ "$OS" = Linux ]; then
  if want tests; then
    (cd Ail-LLM && AIL_FIX=0 .ail-src/ail test src/main.ail) > "$RES/test.log" 2>&1; rc=$?
    put "- ail test src/main.ail: exit $rc, $(grep -E 'passed|failed' "$RES/test.log" | tail -1)"
    [ $rc = 0 ] || { tail -20 "$RES/test.log" | tee -a "$OUT"; die "tests (log $RES/test.log)"; }
  fi
  if want parcheck; then
    (cd Ail-LLM && ./run.sh parcheck) > "$RES/parcheck.log" 2>&1; rc=$?
    put "- parcheck: exit $rc, $(tail -1 "$RES/parcheck.log")"
    [ $rc = 0 ] || die "parcheck (log $RES/parcheck.log)"
  fi
  if [ "$PART" = tests ] || [ "$PART" = parcheck ]; then put "PASS ($PART)"; echo "result: $OUT"; exit 0; fi
  M="${MODEL:-$HOME/models/whisper-large-v3-turbo-mlx}"; mkdir -p "$M"
  get() { [ -s "$2" ] || { curl -fsSL --retry 4 -o "$2.part" "$1" && mv "$2.part" "$2"; } || die "download $1"; }
  get https://huggingface.co/mlx-community/whisper-large-v3-turbo/resolve/main/config.json "$M/config.json"
  get https://huggingface.co/mlx-community/whisper-large-v3-turbo/resolve/main/weights.safetensors "$M/weights.safetensors"
  get https://raw.githubusercontent.com/openai/whisper/main/whisper/assets/multilingual.tiktoken "$M/multilingual.tiktoken"
  get https://github.com/ggml-org/whisper.cpp/raw/master/samples/jfk.wav "$WORK/jfk.wav"
  # Mesa's software Vulkan: the installed one, else its packages unpacked into WORK (no root, nothing installed).
  icd="$(ls /usr/share/vulkan/icd.d/lvp_icd*.json 2>/dev/null | head -1)"
  if [ -z "$icd" ] || ! ldconfig -p | grep -q 'libvulkan\.so\.1'; then
    V="$WORK/lavapipe"; mkdir -p "$V/deb" "$V/root"
    if [ ! -e "$V/ok" ]; then
      pk="$(apt-get -s install --no-install-recommends mesa-vulkan-drivers libvulkan1 2>/dev/null | awk '/^Inst/{print $2}')"
      [ -n "$pk" ] || die "apt names no Vulkan packages"
      # shellcheck disable=SC2086
      (cd "$V/deb" && apt-get download $pk) > "$RES/apt.log" 2>&1 || die "apt-get download (log $RES/apt.log)"
      for d in "$V"/deb/*.deb; do dpkg -x "$d" "$V/root" || die "unpack $d"; done
      touch "$V/ok"
    fi
    L="$V/root/usr/lib/x86_64-linux-gnu"
    export LD_LIBRARY_PATH="$L${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    icd="$V/lvp.json"
    printf '{"file_format_version":"1.0.0","ICD":{"library_path":"%s/libvulkan_lvp.so","api_version":"1.3.0"}}\n' "$L" > "$icd"
  fi
  if [ "$PART" = fetch ]; then put "PASS (fetch): model $M, Vulkan $icd"; echo "result: $OUT"; exit 0; fi
  export AIL_GPU=vulkan VK_ICD_FILENAMES="$icd" VK_DRIVER_FILES="$icd"
  A=("$BIN" whisper "$M" "$WORK/jfk.wav" --vocab "$M/multilingual.tiktoken" "${WARGS[@]}")
  guarded 6500 600 "${A[@]}" > "$RES/cpu.json" 2> "$RES/cpu.err" || { tail -5 "$RES/cpu.err"; die "the CPU run"; }
  put "- CPU: peak $PEAK MB; $(grep '^whisper:' "$RES/cpu.err" | tail -1)"
  AIL_LLM_WHISPER_PROF=1 AIL_LLM_WHISPER_GPU_CHECK=1 guarded 7000 2000 "${A[@]}" --gpu > "$RES/gpu.json" 2> "$RES/gpu.err" \
    || { tail -10 "$RES/gpu.err" | tee -a "$OUT"; die "the --gpu run"; }
  put "- --gpu (software Vulkan, a check and no timing): peak $PEAK MB"
  grep -E 'whisper --gpu|on the CPU' "$RES/gpu.err" | sed 's/^/    /' | tee -a "$OUT"
  grep -q 'this window on the CPU' "$RES/gpu.err" && die "a window fell back to the CPU"
  grep -q 'whisper --gpu check' "$RES/gpu.err" || die "the GPU encoder did not run"
  python3 "$RES/cmp.py" "$RES/gpu.json" "$RES/cpu.json" "--gpu against our CPU path" | tee -a "$OUT"
  [ "${PIPESTATUS[0]}" = 0 ] || die "words or times differ from our CPU path"
  put "PASS ($PART)"; echo "result: $OUT"; exit 0
fi

# ---- macOS ----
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
# CLIP=/path.wav: one more clip, first (the 10.4 s one of the earlier comparisons).
if [ -n "${CLIP:-}" ]; then
  afconvert -f WAVE -d LEI16@16000 -c 1 "$CLIP" "$A/clip.wav" || die "reading $CLIP"
  clips="clip $clips"
fi
cat > "$RES/mlxw.py" <<'PY'
import json, sys, time
import mlx_whisper
t = time.time()
r = mlx_whisper.transcribe(sys.argv[2], path_or_hf_repo=sys.argv[1], language="en", word_timestamps=True,
                           no_speech_threshold=None, hallucination_silence_threshold=2.0)
dt = time.time() - t
json.dump({"text": r["text"], "segments": [{"words": [[x["word"], x["start"], x["end"], x["probability"]]
           for x in s.get("words", [])]} for s in r["segments"]]}, open(sys.argv[3], "w"))
print(f"mlx-whisper: transcribe {dt * 1000:.0f} ms", file=sys.stderr)
PY
put "$(sysctl -n machdep.cpu.brand_string), $(($(sysctl -n hw.memsize) / 1073741824)) GB; mlx-whisper $("$PY" -c 'import importlib.metadata as m; print(m.version("mlx-whisper"), "mlx", m.version("mlx"))')"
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
ours() { # LABEL NAME CLIP extra...
  local lab="$1" nm="$2" c="$3"; shift 3
  one "$lab" "$nm" 6500 "$BIN" whisper "$M" "$A/$c.wav" --vocab "$TIK" "${WARGS[@]}" "$@"
}
cat > "$RES/mlx0.py" <<'PY'
import json, sys, time
import mlx_whisper
t = time.time()
r = mlx_whisper.transcribe(sys.argv[2], path_or_hf_repo=sys.argv[1], language="en", word_timestamps=True, temperature=0.0,
                           no_speech_threshold=None, hallucination_silence_threshold=2.0)
dt = time.time() - t
json.dump({"segments": [{"words": [[x["word"], x["start"], x["end"], x["probability"]]
           for x in s.get("words", [])]} for s in r["segments"]]}, open(sys.argv[3], "w"))
print(f"mlx-whisper: transcribe {dt * 1000:.0f} ms, temperature 0", file=sys.stderr)
PY
[ -s "$A/song.wav" ] || die "no song clip in $A"
passes() { put "    decodes: $(grep -c 'whisper decoder ms' "$RES/$1.err") on the CPU, $(grep 'whisper --gpu decoder ms' "$RES/$1.err" | awk '{n+=$5} END {print n+0}') on the GPU"; }
fell() { grep -q 'on the CPU' "$RES/$1.err" && { put "  something fell back to the CPU in $1"; bad=1; }; }
put ""; put "## words against our CPU path (temperature 0)"
for c in speech song; do
  ours "$c, CPU, no fallback" "t0-cpu-$c" "$c" --no-fallback || bad=1
  AIL_LLM_WHISPER_PROF=1 ours "$c, --gpu, no fallback" "t0-gpu-$c" "$c" --no-fallback --gpu || bad=1; passes "t0-gpu-$c"; fell "t0-gpu-$c"
  "$PY" "$RES/cmp.py" "$RES/t0-gpu-$c.json" "$RES/t0-cpu-$c.json" "--gpu against our CPU path, $c" | tee -a "$OUT"
  [ "${PIPESTATUS[0]}" = 0 ] || bad=1
done
sed 's/language="en", word_timestamps=True,/language="en", word_timestamps=True, condition_on_previous_text=False,/' "$RES/mlxw.py" > "$RES/mlxn.py"
grep -q condition_on_previous_text "$RES/mlxn.py" || die "the mlx-whisper script"
put ""; put "## song as Lyric Studio runs it (no previous text, one sample a temperature), 3 rounds in turn"
for r in 1 2 3; do
  one "mlx-whisper, run $r" "nc-mlx-$r" 6500 "$PY" "$RES/mlxn.py" "$M" "$A/song.wav" "$RES/nc-$r.mlx.json" || bad=1
  AIL_LLM_WHISPER_PROF=1 ours "ours, --gpu, run $r" "nc-gpu-$r" song --no-condition --gpu || bad=1; passes "nc-gpu-$r"; fell "nc-gpu-$r"
  AIL_LLM_WHISPER_GPU_DEC=0 AIL_LLM_WHISPER_PROF=1 ours "ours, --gpu, decoder on the CPU, run $r" "nc-deccpu-$r" song --no-condition --gpu || bad=1; passes "nc-deccpu-$r"
done
"$PY" "$RES/cmp.py" "$RES/nc-gpu-1.json" "$RES/nc-deccpu-1.json" "decoder on the GPU against the CPU (not in the verdict)" | tee -a "$OUT"
put ""; put "## song with the previous text, fallback as mlx-whisper's transcribe, one round"
one "mlx-whisper" fb-mlx 6500 "$PY" "$RES/mlxw.py" "$M" "$A/song.wav" "$RES/fb.mlx.json" || bad=1
AIL_LLM_WHISPER_PROF=1 ours "ours, --gpu" fb-gpu song --gpu || bad=1; passes fb-gpu; fell fb-gpu
AIL_LLM_WHISPER_GPU_DEC=0 AIL_LLM_WHISPER_PROF=1 ours "ours, --gpu, decoder on the CPU" fb-deccpu song --gpu || bad=1; passes fb-deccpu
"$PY" "$RES/cmp.py" "$RES/fb-gpu.json" "$RES/fb-deccpu.json" "decoder on the GPU against the CPU, with previous text (not in the verdict)" | tee -a "$OUT"
# Each job of a step in a command buffer of its own: which jobs take the time, for one decode and for five at once.
put ""; put "## the jobs of a step (single: the speech clip; five: the same with every temperature but 0 at once)"
AIL_GPU_CHUNK_TIMING=1 AIL_LLM_WHISPER_PROF=2 ours "ours, jobs apart" jobs speech --gpu --logprob-threshold 0 || bad=1
"$PY" - "$RES/jobs.err" <<'PY' | tee -a "$OUT"
import collections, re, statistics, sys
# The runs with the most common number of chunks are the steps; the k-th job's median time over the steps of each kind.
runs, cur, kind = [], [], "single"
for line in open(sys.argv[1], errors="replace"):
    m = re.match(r"chunk (\d+): .* start (-?[\d.]+) end (-?[\d.]+) gap", line)
    if m:
        if int(m[1]) == 0 and cur: runs.append(cur); cur = []
        cur.append(float(m[3]) - float(m[2]))
if cur: runs.append(cur)
size = collections.Counter(len(r) for r in runs).most_common(1)[0][0] if runs else 0
steps = [r for r in runs if len(r) == size]
print(f"  {len(runs)} runs, {len(steps)} of {size} jobs")
for name, part in (("first 40 steps", steps[:40]), ("last 40 steps", steps[-40:])):
    if part: print(f"  {name}, median ms a job: " + " ".join(f"{statistics.median(c):.3f}" for c in zip(*part)) + f"; sum {sum(statistics.median(c) for c in zip(*part)):.2f}")
PY
head -8 "$RES/jobs.err" | cut -c1-300 | sed 's/^/    /' | tee -a "$OUT"
put ""; [ "$bad" = 0 ] && put "PASS" || put "FAIL: see above"
echo "result: $OUT"
exit "$bad"
