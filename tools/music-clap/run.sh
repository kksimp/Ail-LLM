#!/bin/bash
# Lane small-audio, Mac job 2: the sound tagger (CLAP), `ail-llm clap` (Ail-LLM main) against the engine's own
# clap_tags.py (PyTorch), same model, same audio. Run from anywhere: bash .../clap-job/run.sh
# Uses only files already on the Mac (engine model cache) plus song25.wav from this folder.
# Quiet-Mac rule: waits for no mac-gate and load < 3; model copied to internal disk; two runs each.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
W="$HOME/ail-train-work/music-parity"
OUT="$W/clap-out"
mkdir -p "$W/models" "$OUT"
LOG="$OUT/result.txt"
: > "$LOG"
say() { echo "$*" | tee -a "$LOG"; }

ENG="$HOME/Documents/Projects/music/engine"
REPO="models--laion--larger_clap_general"
SRC="$ENG/models/hf/hub/$REPO"
HFH="$W/models/hf"
# 1. the model on internal disk: the HF cache entry (for the engine) and a plain folder (for ail-llm)
if [ ! -d "$HFH/hub/$REPO" ]; then
    mkdir -p "$HFH/hub" && cp -R "$SRC" "$HFH/hub/" || { say "cannot copy $SRC"; exit 1; }
fi
SNAP="$(ls -d "$HFH/hub/$REPO"/snapshots/*/ | head -1)"
[ -n "$SNAP" ] || { say "no snapshot under $HFH/hub/$REPO"; exit 1; }
M="$W/models/clap"
mkdir -p "$M"
for f in config.json tokenizer.json vocab.json merges.txt preprocessor_config.json special_tokens_map.json tokenizer_config.json; do
    [ -e "$SNAP/$f" ] && cp -L "$SNAP/$f" "$M/"
done

# 2. a Python with torch + transformers + librosa: the engine's venvs first
PY=""
for p in "$ENG/.venv-llm/bin/python" "$ENG/ACE-Step-1.5/.venv/bin/python" "$ENG/.venv-vc/bin/python" "$ENG/.venv-img/bin/python" python3; do
    if "$p" -c "import torch, transformers, librosa" 2>/dev/null; then PY="$p"; break; fi
done
[ -n "$PY" ] || { say "no python with torch+transformers+librosa"; exit 1; }
say "python $PY: $("$PY" -c 'import torch, transformers; print("torch", torch.__version__, "transformers", transformers.__version__, "threads", torch.get_num_threads())')"

# 3. ail-llm at main
R="$W/Ail-LLM"
if [ ! -d "$R/.git" ]; then
    url="$(git -C "$HOME/ail-train-work/ail-llm-chat" remote get-url origin 2>/dev/null || echo https://github.com/kksimp/Ail-LLM.git)"
    git clone -q "$url" "$R" || { say "clone failed"; exit 1; }
fi
git -C "$R" fetch -q origin main && git -C "$R" checkout -q --detach FETCH_HEAD || { say "fetch failed"; exit 1; }
say "ail-llm $(git -C "$R" log --oneline -1)"
(cd "$R" && ./run.sh build > "$OUT/build.log" 2>&1) || { say "build failed, see $OUT/build.log"; tail -20 "$OUT/build.log"; exit 1; }
if [ ! -f "$M/model.safetensors" ]; then
    if [ -e "$SNAP/pytorch_model.bin" ]; then
        "$PY" "$R/tools/pt_to_safetensors.py" "$SNAP/pytorch_model.bin" "$M/model.safetensors" || { say "convert failed"; exit 1; }
    else
        cp -L "$SNAP/model.safetensors" "$M/" || { say "no weights in $SNAP"; exit 1; }
    fi
fi

# 4. the inputs: song25.wav (25 s, one clip) and song75.wav (it three times: 75 s, three clips as the engine takes them)
cp "$HERE/song25.wav" "$OUT/"
cp "$ENG/clap_tags.py" "$OUT/clap_tags.py" || { say "no $ENG/clap_tags.py"; exit 1; }
"$PY" - "$OUT" <<'PYEOF'
import sys, numpy as np, soundfile as sf
o = sys.argv[1]
y, sr = sf.read(o + "/song25.wav", dtype="float32")
sf.write(o + "/song75.wav", np.concatenate([y, y, y]), sr, subtype="FLOAT")
PYEOF

quiet() {
    for _ in $(seq 1 180); do
        l=$(sysctl -n vm.loadavg | awk '{print $2}')
        if ! pgrep -f mac-gate >/dev/null && awk "BEGIN{exit !($l < 3)}"; then return; fi
        sleep 10
    done
    say "warning: Mac not quiet after 30 min (load $l)"
}
peak() { awk '/maximum resident/{printf "%.0f MB", $1/1048576}' "$1"; }

say "machine $(sysctl -n machdep.cpu.brand_string), $(sysctl -n hw.ncpu) cores"
for song in song25 song75; do
    for run in 1 2; do
        quiet; say "$song run $run, load $(sysctl -n vm.loadavg)"
        s=$(python3 -c 'import time; print(time.time())')
        AIL_CLAP_PROF=1 /usr/bin/time -l "$R/build/ail-llm" clap "$M" "$OUT/$song.wav" > "$OUT/ail_$song.json" 2> "$OUT/ail_$song.err"
        e=$(python3 -c "import time; print('%.2f' % (time.time() - $s))")
        say "  ail-llm: wall $e s, peak $(peak "$OUT/ail_$song.err"); $(grep -E '^load ' "$OUT/ail_$song.err")"
        quiet
        s=$(python3 -c 'import time; print(time.time())')
        HF_HOME="$HFH" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /usr/bin/time -l "$PY" "$OUT/clap_tags.py" "$OUT/$song.wav" > "$OUT/torch_$song.json" 2> "$OUT/torch_$song.err"
        e=$(python3 -c "import time; print('%.2f' % (time.time() - $s))")
        say "  engine (torch): wall $e s, peak $(peak "$OUT/torch_$song.err")"
    done
    python3 - "$OUT/ail_$song.json" "$OUT/torch_$song.json" <<'PYEOF' | tee -a "$LOG"
import json, sys
def last(p):
    for l in reversed(open(p).read().splitlines()):
        if l.startswith("{"): return json.loads(l)
    return None
a, t = last(sys.argv[1]), last(sys.argv[2])
if a is None or t is None:
    print("  compare: missing output (see the .json/.err files)"); sys.exit()
d = max([abs(a["scores"].get(k, 99) - v) for k, v in t["scores"].items()] or [0])
print("  same tags: %s, same effects: %s, same top-20 scores: %s (max diff %.2f)" % (a["tags"] == t["tags"], a["effects"] == t["effects"], list(a["scores"]) == list(t["scores"]), d))
print("  torch:", json.dumps(t)); print("  ail:  ", json.dumps(a))
PYEOF
done
say "done: $LOG"
