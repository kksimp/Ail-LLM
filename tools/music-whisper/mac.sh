#!/usr/bin/env bash
# Lane whisper, Mac job: ail-llm `whisper` (CPU, and the opt-in Core ML encoder `--neural`) against
# mlx-whisper (GPU) on the engine's own model, the same audio. Self-contained: makes its own speech
# with `say`, and takes one song from the engine's outputs if there is one. Prints text only.
# Quiet-Mac rule: waits for load < 3 and no mac-gate; model copied to internal disk; two runs each.
# Usage: bash mac.sh [BRANCH]
set -uo pipefail
branch="${1:-claude/project-thread-4r88b5}"
w="$HOME/ail-train-work/whisper-mac"; mkdir -p "$w"; cd "$w"
log() { echo "[$(date -u +%H:%M:%S)] $*" >&2; }
music="$HOME/Documents/Projects/music"
[ -d "$music/engine" ] || music="/Volumes/MacApkDrive/MovedFromMac/Users/macintosh/Documents/Projects/music"
py="$music/engine/.venv-llm/bin/python"
[ -x "$py" ] || { echo "no engine .venv-llm python under $music/engine"; exit 1; }

# ail-llm at the branch
if [ ! -d Ail-LLM/.git ]; then git clone -q https://github.com/kksimp/Ail-LLM; fi
git -C Ail-LLM fetch -q origin "$branch" && git -C Ail-LLM checkout -q -B lane FETCH_HEAD
log "building ail-llm $(git -C Ail-LLM rev-parse --short HEAD)"
(cd Ail-LLM && ./run.sh build >/dev/null) || { echo "ail-llm build failed"; exit 1; }

# The engine's speech model: the MLX directory mlx-whisper uses (config.json + weights.safetensors).
src=""
for d in "$music/engine/models"/*whisper* "$music/engine/models"/*/*whisper* \
         "$HOME/.cache/huggingface/hub"/models--mlx-community--whisper-large-v3-turbo/snapshots/*; do
  if [ -f "$d/weights.safetensors" ] && [ -f "$d/config.json" ]; then src="$d"; break; fi
done
[ -n "$src" ] || { echo "no MLX whisper model found (engine/models or the HF cache)"; exit 1; }
m="$w/model"; mkdir -p "$m"
for f in config.json weights.safetensors; do
  [ -s "$m/$f" ] && [ "$(stat -f %z "$m/$f")" = "$(stat -Lf %z "$src/$f")" ] || cp -L "$src/$f" "$m/$f"
done
tik="$("$py" -c 'import mlx_whisper, os; print(os.path.join(os.path.dirname(mlx_whisper.__file__), "assets", "multilingual.tiktoken"))')"
[ -s "$tik" ] || { echo "no multilingual.tiktoken in mlx_whisper"; exit 1; }
log "model from $src"

# Audio: generated speech (say), and the first 90 s of one engine output song if any.
a="$w/audio"; mkdir -p "$a"
if [ ! -s "$a/speech.wav" ]; then
  say -o "$a/speech.aiff" "Ask not what your country can do for you. The lookout signalled the three master from Smyrna, Trieste and Naples. Go tell it on the mountain, over the hills and everywhere. Deck the halls with boughs of holly, fa la la la la, la la la la. Twelve drummers drumming, eleven pipers piping, ten lords a leaping."
  afconvert -f WAVE -d LEI16@16000 -c 1 "$a/speech.aiff" "$a/speech.wav"
fi
clips="speech"
song="$(find "$music/engine/outputs" -name '*.wav' -size +500k 2>/dev/null | head -1)"
if [ -n "$song" ] && [ ! -s "$a/song.wav" ]; then
  afconvert -f WAVE -d LEI16@16000 -c 1 "$song" "$a/song_full.wav" && \
  "$py" - "$a/song_full.wav" "$a/song.wav" <<'EOF'
import sys, wave
r = wave.open(sys.argv[1]); o = wave.open(sys.argv[2], "wb"); o.setparams(r.getparams())
o.writeframes(r.readframes(min(r.getnframes(), 90 * r.getframerate()))); o.close()
EOF
fi
[ -s "$a/song.wav" ] && clips="speech song"

# mlx-whisper runner: same options as the engine (language en, word timestamps, no_speech off,
# hallucination_silence 2.0), JSON with words like ail-llm's.
cat > "$w/mlxw.py" <<'EOF'
import json, resource, sys, time
import mlx_whisper
t = time.time()
r = mlx_whisper.transcribe(sys.argv[2], path_or_hf_repo=sys.argv[1], language="en", word_timestamps=True,
                           no_speech_threshold=None, hallucination_silence_threshold=2.0)
dt = time.time() - t
json.dump({"text": r["text"], "segments": [{"start": s["start"], "end": s["end"], "text": s["text"],
           "words": [[x["word"], x["start"], x["end"], x["probability"]] for x in s.get("words", [])]}
           for s in r["segments"]]}, open(sys.argv[3], "w"))
print(f"mlx-whisper {dt:.2f} s, max RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1048576} MB")
EOF
cat > "$w/cmp.py" <<'EOF'
import json, sys, difflib
a = json.load(open(sys.argv[1])); b = json.load(open(sys.argv[2]))
def words(d): return [(w[0].strip(), w[1], w[2]) for s in d["segments"] for w in s["words"]]
wa, wb = words(a), words(b)
sm = difflib.SequenceMatcher(a=[w[0] for w in wa], b=[w[0] for w in wb], autojunk=False)
same = sum(x.size for x in sm.get_matching_blocks())
d = [max(abs(wa[x.a + k][1] - wb[x.b + k][1]), abs(wa[x.a + k][2] - wb[x.b + k][2])) for x in sm.get_matching_blocks() for k in range(x.size)]
print(f"  words {len(wa)} vs {len(wb)}, same {same}; times within 20 ms {sum(1 for v in d if v <= 0.0201)}/{len(d)}, max diff {max(d) if d else 0:.2f} s")
EOF

wait_quiet() {
  for _ in $(seq 1 60); do
    l=$(sysctl -n vm.loadavg | awk '{print $2}')
    if ! pgrep -f mac-gate >/dev/null && awk "BEGIN{exit !($l < 3)}"; then return; fi
    sleep 30
  done
  echo "(machine not quiet: load $(sysctl -n vm.loadavg))"
}
ail() { # label, extra args...
  local lab="$1"; shift
  /usr/bin/time -l Ail-LLM/build/ail-llm whisper "$m" "$f_wav" --vocab "$tik" --words --json --hallucination-silence 2.0 "$@" > "$w/$f.$lab.json" 2> "$w/err.txt"
  echo "  ail-llm $lab: $(grep '^whisper:' "$w/err.txt" | tail -1); max RSS $(awk '/maximum resident/ {print int($1/1048576)}' "$w/err.txt") MB"
  grep -i "core ml\|failed\|error" "$w/err.txt" | head -3 | sed 's/^/    /'
}

echo "# whisper lane Mac job, $(hostname), $(date -u)"
echo "$(sysctl -n machdep.cpu.brand_string), ail-llm $(git -C Ail-LLM rev-parse --short HEAD), mlx-whisper $("$py" -c 'import importlib.metadata as m; print(m.version("mlx-whisper"))')"
# First --neural run writes and compiles the Core ML encoder (timed apart).
f=speech; f_wav="$a/speech.wav"
echo "## Core ML encoder build (first --neural run)"
ail neural-build --neural
for f in $clips; do
  f_wav="$a/$f.wav"
  echo "## $f ($("$py" -c "import wave,sys; r=wave.open(sys.argv[1]); print(round(r.getnframes()/r.getframerate(),1))" "$f_wav") s)"
  for rep in 1 2; do
    wait_quiet
    echo "  $("$py" "$w/mlxw.py" "$m" "$f_wav" "$w/$f.mlx.json" 2>/dev/null | tail -1) (run $rep)"
    wait_quiet; ail cpu
    wait_quiet; ail neural --neural
    wait_quiet; ail neural-gpu --neural-units gpu
  done
  echo " ail-llm CPU vs mlx-whisper:"; "$py" "$w/cmp.py" "$w/$f.cpu.json" "$w/$f.mlx.json"
  echo " ail-llm --neural vs mlx-whisper:"; "$py" "$w/cmp.py" "$w/$f.neural.json" "$w/$f.mlx.json"
  echo " ail-llm --neural vs CPU:"; "$py" "$w/cmp.py" "$w/$f.neural.json" "$w/$f.cpu.json"
  echo " text (mlx): $("$py" -c "import json,sys; print(json.load(open(sys.argv[1]))['text'][:300])" "$w/$f.mlx.json")"
  echo " text (ail-llm CPU): $("$py" -c "import json,sys; print(json.load(open(sys.argv[1]))['text'][:300])" "$w/$f.cpu.json")"
done
