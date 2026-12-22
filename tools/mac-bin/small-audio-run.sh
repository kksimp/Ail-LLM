#!/bin/bash
# Lane small-audio, Mac job: `clap --gpu` and `dereverb --gpu` (Ail-LLM PR 597) against ail-llm's CPU path (main) and
# the engine's own runs: clap_tags.py on PyTorch CPU, neural_dereverb on onnxruntime CPU (never CoreML: it leaked to
# 65 GB). Same model, same input, 3 rounds, old and new in turn.
# Booking: 8 cores, 3000 MB peak (estimate), 45 minutes with the two builds, GPU yes, quiet yes.
# Uses only files already on the Mac plus voice20.wav, song25.wav and engine_dereverb.py from this folder.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
W="$HOME/ail-train-work/music-parity"
OUT="$W/small-audio-gpu"
mkdir -p "$W/models" "$OUT"
LOG="$OUT/result.txt"
: > "$LOG"
say() { echo "$*" | tee -a "$LOG"; }
BRANCH="${BRANCH:-claude/project-thread-9nfna9}"
ENG="$HOME/Documents/Projects/music/engine"

DR="$W/models/dereverb-room.fp16.onnx"
[ -f "$DR" ] || cp "$ENG/models/dereverb-room.fp16.onnx" "$DR" || { say "no dereverb model"; exit 1; }
REPO="models--laion--larger_clap_general"
HFH="$W/models/hf"
if [ ! -d "$HFH/hub/$REPO" ]; then
    mkdir -p "$HFH/hub" && cp -R "$ENG/models/hf/hub/$REPO" "$HFH/hub/" || { say "cannot copy the CLAP model"; exit 1; }
fi
SNAP="$(ls -d "$HFH/hub/$REPO"/snapshots/*/ | head -1)"
CM="$W/models/clap"
mkdir -p "$CM"
for f in config.json tokenizer.json vocab.json merges.txt preprocessor_config.json special_tokens_map.json tokenizer_config.json; do
    [ -e "$SNAP/$f" ] && cp -L "$SNAP/$f" "$CM/"
done

pick() { for p in "$ENG/.venv-llm/bin/python" "$ENG/.venv-vc/bin/python" "$ENG/ACE-Step-1.5/.venv/bin/python" "$ENG/.venv-img/bin/python" python3; do "$p" -c "import $1" 2>/dev/null && { echo "$p"; return; }; done; }
PYT="$(pick torch,transformers,librosa,soundfile)"
PYO="$(pick onnxruntime,soundfile,numpy)"
[ -n "$PYT" ] || say "no python with torch+transformers: engine CLAP rows skipped"
[ -n "$PYO" ] || say "no python with onnxruntime: engine dereverb rows skipped"

# ready binaries: OLD = main (the CPU path), NEW = the PR; nothing is built here
OLD="${OLD:?set OLD}"; NEW="${NEW:?set NEW}"
for b in "$OLD" "$NEW"; do [ -x "$b" ] || { say "no binary $b"; exit 1; }; say "binary $(shasum -a 256 "$b")"; done
[ -f "$CM/model.safetensors" ] || "$NEW" pt2st "$SNAP/pytorch_model.bin" "$CM/model.safetensors" >/dev/null || { say "convert failed"; exit 1; }

cp "$HERE/engine_dereverb.py" "$OUT/"
# test clips from audio already on this Mac: VOICE (a voice recording) and SONG (a song), any file soundfile reads
"${PYT:-python3}" - "${VOICE:?set VOICE}" "${SONG:?set SONG}" "$OUT" <<'PYEOF' || { say "clips not made"; exit 1; }
import sys, numpy as np, soundfile as sf
def clip(src, dst, sr, seconds):
    y, r = sf.read(src, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if r != sr:
        import librosa
        y = librosa.resample(y, orig_sr=r, target_sr=sr)
    n = sr * seconds
    if len(y) < n: sys.exit(f"{src} is shorter than {seconds} s")
    s = min(sr * 10, len(y) - n)
    y = y[s:s + n]
    if float(np.abs(y).max()) < 0.01: sys.exit(f"{src}: the clip is silent")
    sf.write(dst, y, sr, subtype="FLOAT")
clip(sys.argv[1], sys.argv[3] + "/voice20.wav", 44100, 20)
clip(sys.argv[2], sys.argv[3] + "/song25.wav", 48000, 25)
PYEOF
cp "$ENG/clap_tags.py" "$OUT/clap_tags.py" || say "no clap_tags.py"
"${PYT:-python3}" - "$OUT" <<'PYEOF' || say "song75 not made"
import sys, numpy as np, soundfile as sf
o = sys.argv[1]
y, sr = sf.read(o + "/song25.wav", dtype="float32")
sf.write(o + "/song75.wav", np.concatenate([y, y, y]), sr, subtype="FLOAT")
PYEOF

peak() { awk '/maximum resident/{r=$1} /peak memory footprint/{f=$1} END{printf "rss %.0f MB, footprint %.0f MB", r/1048576, f/1048576}' "$1"; }
# run NAME command...: stdout to NAME.out, times and memory to the log
run() {
    local n="$1"; shift
    local s e
    s=$(python3 -c 'import time; print(time.time())')
    /usr/bin/time -l "$@" > "$OUT/$n.out" 2> "$OUT/$n.err"
    local rc=$?
    e=$(python3 -c 'import time; print(time.time())')
    say "  $n: $(python3 -c "print(f'{$e-$s:.2f} s')") wall, $(peak "$OUT/$n.err"), exit $rc"
    grep -h "pieces\|^load\|on the CPU\|audio in" "$OUT/$n.out" "$OUT/$n.err" 2>/dev/null | sed 's/^/      /' | tee -a "$LOG"
}
clap() { run "$1-$2" "$3" clap "$CM" "$OUT/$2.wav" "${@:4}"; }
say "machine $(sysctl -n machdep.cpu.brand_string), $(sysctl -n hw.ncpu) cores"
for round in 1 2 3; do
    for song in song25 song75; do
        say "$song round $round, load $(sysctl -n vm.loadavg)"
        clap cpu $song "$OLD"
        clap gpu $song "$NEW" --gpu
        AIL_AUDIO_GPU=plain clap gpuplain $song "$NEW" --gpu
        [ -n "$PYT" ] && HF_HOME="$HFH" HF_HUB_OFFLINE=1 run "engine-$song" "$PYT" "$OUT/clap_tags.py" "$OUT/$song.wav"
    done
    say "dereverb round $round, load $(sysctl -n vm.loadavg)"
    run dr-cpu "$OLD" dereverb "$DR" "$OUT/voice20.wav" "$OUT/dr-cpu.wav"
    run dr-gpu "$NEW" dereverb "$DR" "$OUT/voice20.wav" "$OUT/dr-gpu.wav" --gpu
    AIL_AUDIO_GPU=plain run dr-gpuplain "$NEW" dereverb "$DR" "$OUT/voice20.wav" "$OUT/dr-gpuplain.wav" --gpu
    [ -n "$PYO" ] && DR_PROV=cpu run dr-ort "$PYO" "$OUT/engine_dereverb.py" "$DR" "$OUT/voice20.wav" "$OUT/dr-ort.wav"
done

# one round of each audio model's outputs against the CPU path's
for song in song25 song75; do
    for k in gpu gpuplain engine; do
        f="$OUT/$k-$song.out"
        [ -f "$f" ] || continue
        python3 - "$OUT/cpu-$song.out" "$f" "$k $song" <<'PYEOF' | tee -a "$LOG"
import sys, json
def last(p):
    return json.loads([l for l in open(p) if l.startswith("{")][-1])
a, b = last(sys.argv[1]), last(sys.argv[2])
d = [abs(a["scores"][k] - b["scores"].get(k, 0)) for k in a["scores"]]
print(f"  {sys.argv[3]} vs cpu: tags {a['tags'] == b['tags']}, effects {a['effects'] == b['effects']}, largest score difference {max(d):.2f}")
PYEOF
    done
done
[ -n "$PYO" ] && "$PYO" - "$OUT" <<'PYEOF' | tee -a "$LOG"
import sys, os, numpy as np, soundfile as sf
o = sys.argv[1]
a, _ = sf.read(o + "/dr-cpu.wav")
for k in ["dr-gpu", "dr-gpuplain", "dr-ort"]:
    if os.path.exists(f"{o}/{k}.wav"):
        b, _ = sf.read(f"{o}/{k}.wav"); d = a - b
        print(f"  {k} vs cpu: SNR {10 * np.log10((a**2).sum() / max((d**2).sum(), 1e-30)):.1f} dB, max {np.abs(d).max():.1e}")
PYEOF
say "done: $LOG"
