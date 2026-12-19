#!/bin/bash
# Lane small-audio, Mac job 1: dereverb timing, ail-llm (PR 451) vs the engine's onnxruntime
# (CoreML then CPU, as vocalpolish.py runs it, and CPU only). Run from anywhere:
#   bash /Volumes/ailshare/.../small-audio/run.sh   (or a copy of this folder)
# Quiet-Mac rule: waits for no mac-gate and load < 3; model copied to internal disk; two runs each.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
W="$HOME/ail-train-work/music-parity"
mkdir -p "$W/models" "$W/small-audio-out"
OUT="$W/small-audio-out"
LOG="$OUT/result.txt"
: > "$LOG"
say() { echo "$*" | tee -a "$LOG"; }

ENG="$HOME/Documents/Projects/music/engine"
SRC="$ENG/models/dereverb-room.fp16.onnx"
MODEL="$W/models/dereverb-room.fp16.onnx"
if [ ! -f "$MODEL" ]; then cp "$SRC" "$MODEL" || { say "cannot copy $SRC"; exit 1; }; fi
cp "$HERE/voice20.wav" "$HERE/engine_dereverb.py" "$OUT/"

# ail-llm at BRANCH (default main)
R="$W/Ail-LLM"
if [ ! -d "$R/.git" ]; then
    url="$(git -C "$HOME/ail-train-work/ail-llm-chat" remote get-url origin 2>/dev/null || echo https://github.com/kksimp/Ail-LLM.git)"
    git clone -q "$url" "$R" || { say "clone failed"; exit 1; }
fi
BRANCH="${BRANCH:-main}"
git -C "$R" fetch -q origin "$BRANCH" && git -C "$R" checkout -q --detach FETCH_HEAD || { say "fetch failed"; exit 1; }
say "ail-llm $(git -C "$R" log --oneline -1)"
(cd "$R" && ./run.sh build > "$OUT/build.log" 2>&1) || { say "build failed, see $OUT/build.log"; tail -20 "$OUT/build.log"; exit 1; }

# a Python with onnxruntime: the engine's venvs first
PY=""
for p in "$ENG/.venv-llm/bin/python" "$ENG/.venv-vc/bin/python" "$ENG/ACE-Step-1.5/.venv/bin/python" "$ENG/.venv-img/bin/python" python3; do
    if "$p" -c "import onnxruntime, soundfile, numpy" 2>/dev/null; then PY="$p"; break; fi
done
[ -n "$PY" ] && say "python $PY, onnxruntime $("$PY" -c 'import onnxruntime as o; print(o.__version__, o.get_available_providers())')" || say "no python with onnxruntime+soundfile: engine rows skipped"

quiet() {
    for _ in $(seq 1 180); do
        l=$(sysctl -n vm.loadavg | awk '{print $2}')
        if ! pgrep -f mac-gate >/dev/null && awk "BEGIN{exit !($l < 3)}"; then return; fi
        sleep 10
    done
    say "warning: Mac not quiet after 30 min (load $l)"
}

say "machine $(sysctl -n machdep.cpu.brand_string), $(sysctl -n hw.ncpu) cores"
for run in 1 2; do
    quiet; say "run $run, load $(sysctl -n vm.loadavg)"
    s=$(date +%s)
    /usr/bin/time -l "$R/build/ail-llm" dereverb "$MODEL" "$OUT/voice20.wav" "$OUT/ail.wav" > "$OUT/ail.txt" 2>&1
    say "  ail-llm: $(grep 'pieces' "$OUT/ail.txt") ; wall $(( $(date +%s) - s )) s; peak $(awk '/maximum resident/{printf "%.0f MB", $1/1048576}' "$OUT/ail.txt")"
    if [ -n "$PY" ]; then
        for prov in coreml cpu; do
            quiet
            DR_PROV=$prov /usr/bin/time -l "$PY" "$OUT/engine_dereverb.py" "$MODEL" "$OUT/voice20.wav" "$OUT/ort_$prov.wav" > "$OUT/ort_$prov.txt" 2>&1
            say "  onnxruntime $prov: $(grep 'audio in' "$OUT/ort_$prov.txt"); peak $(awk '/maximum resident/{printf "%.0f MB", $1/1048576}' "$OUT/ort_$prov.txt")"
        done
    fi
done
if [ -n "$PY" ]; then
    "$PY" - "$OUT" <<'PYEOF' | tee -a "$LOG"
import sys, numpy as np, soundfile as sf
o = sys.argv[1]
a, _ = sf.read(o + "/ail.wav"); c, _ = sf.read(o + "/ort_cpu.wav"); m, _ = sf.read(o + "/ort_coreml.wav")
def snr(x, r): d = x - r; return "SNR %.1f dB, max %.2e" % (10 * np.log10((r**2).sum() / (d**2).sum()), abs(d).max())
print("ail vs ort cpu:", snr(a, c)); print("ort coreml vs ort cpu:", snr(m, c)); print("ail vs ort coreml:", snr(a, m))
PYEOF
fi
say "done: $LOG"
