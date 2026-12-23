#!/usr/bin/env bash
# Lane small-audio, PC job (WSL2, RTX 3070 + Ryzen 9 5900X), 2026-12-23: `demucs`, `clap` and `dereverb --gpu` on CUDA
# against PyTorch CUDA (demucs, CLAP) and onnxruntime CUDA and CPU (dereverb). Whole commands, three runs each in turn,
# wall time, peak host memory and GPU memory, outputs compared. Then `demucs` by kernel. Folder-local only: a Python
# venv and the models in WORK (first run downloads about 4 GB). Deletes nothing; outputs stay in the results folder.
# Run: bash pc-gpu.sh from anywhere in WSL2. Book: 12 cores, 6 GB, the GPU, about 25 minutes with downloads and build.
set -uo pipefail
WORK="${WORK:-$HOME/ail-work/small-audio-gpu}"
LLM_BRANCH="${LLM_BRANCH:-5daddaee080777be8575fffc58986e5b2c5acb63}"  # Ail-LLM PR 597
STAMP="$(date -u +%Y%m%dT%H%MZ)"
RES="$WORK/results-$STAMP"
mkdir -p "$WORK" "$RES"
log() { echo "[$(date +%T)] $*" | tee -a "$RES/summary.txt"; }
export AIL_GPU=cuda
log "host $(hostname), $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || echo 'no nvidia-smi'), $(nproc) threads"

VENV="$WORK/venv"
if [ ! -f "$VENV/.ready" ]; then
    python3 -m venv "$VENV" || { log "python3 -m venv failed"; exit 1; }
    "$VENV/bin/pip" -q install --upgrade pip
    "$VENV/bin/pip" -q install torch torchaudio demucs numpy soundfile onnxruntime-gpu "transformers<5" librosa huggingface_hub safetensors >"$RES/pip.log" 2>&1 \
        && touch "$VENV/.ready" || { log "pip failed"; tail -20 "$RES/pip.log"; exit 1; }
fi
PY="$VENV/bin/python"
log "python: $("$PY" -c 'import torch, transformers, onnxruntime as o; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "| transformers", transformers.__version__, "| onnxruntime", o.__version__)' 2>&1 | tail -1)"

DR="$WORK/dereverb-room.fp16.onnx"
[ -f "$DR" ] || curl -sfL -o "$DR" https://huggingface.co/audiojs/dereverb-room/resolve/main/dereverb-room.fp16.onnx || { log "dereverb download failed"; exit 1; }
export HF_HOME="$WORK/hf"
CLAPDIR="$("$PY" -c 'from huggingface_hub import snapshot_download as s; print(s("laion/larger_clap_general"))')" || { log "CLAP download failed"; exit 1; }
CM="$WORK/clap"; mkdir -p "$CM"
for f in config.json tokenizer.json vocab.json merges.txt preprocessor_config.json special_tokens_map.json tokenizer_config.json; do cp -L "$CLAPDIR/$f" "$CM/" 2>/dev/null; done
DM="$WORK/htdemucs.safetensors"
[ -f "$DM" ] || curl -sfL -o "$DM" https://huggingface.co/adefossez/HTDemucs/resolve/main/955717e8.safetensors || { log "demucs download failed"; exit 1; }
"$PY" -c "from demucs.pretrained import get_model; get_model('htdemucs')" >/dev/null 2>&1 || log "demucs package could not fetch its model"

[ -d "$WORK/Ail-LLM/.git" ] || git clone -q https://github.com/kksimp/Ail-LLM "$WORK/Ail-LLM"
git -C "$WORK/Ail-LLM" fetch -q origin "$LLM_BRANCH" && git -C "$WORK/Ail-LLM" checkout -q -f --detach FETCH_HEAD
log "ail-llm $(git -C "$WORK/Ail-LLM" rev-parse --short HEAD), AIL pin $(cat "$WORK/Ail-LLM/.ail-version")"
(cd "$WORK/Ail-LLM" && ./run.sh build) >"$RES/build.log" 2>&1 || { log "build failed"; tail -30 "$RES/build.log"; exit 1; }
LLM="$WORK/Ail-LLM/build/ail-llm"
[ -f "$CM/model.safetensors" ] || "$PY" "$WORK/Ail-LLM/tools/pt_to_safetensors.py" "$CLAPDIR/pytorch_model.bin" "$CM/model.safetensors" || { log "convert failed"; exit 1; }

cat > "$WORK/engine_dereverb.py" <<'PYEOF'
# The engine's neural_dereverb (vocalpolish.py), copied verbatim except: providers by DR_PROV (coreml = the engine's order, cpu = CPU only), and timing.
# usage: engine_dereverb.py MODEL.onnx IN.wav OUT.wav
import os, sys, time, numpy as np, soundfile as sf
DEREVERB_ONNX = sys.argv[1]
def _hann(n):
    return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float32)   # periodic, like torch


def _stft_c(x, n=2048, hop=512):
    """Centered (reflect) STFT -> [bins, frames] complex, torch.stft-style."""
    w = _hann(n)
    p = np.pad(x, n // 2, mode="reflect")
    frames = 1 + (len(p) - n) // hop
    idx = np.arange(n)[None, :] + hop * np.arange(frames)[:, None]
    return np.fft.rfft(p[idx] * w, axis=1).T


def _istft_c(S, length, n=2048, hop=512):
    w = _hann(n)
    fr = np.fft.irfft(S.T, n, axis=1).astype(np.float32) * w
    total = n + hop * (len(fr) - 1)
    out = np.zeros(total, np.float32)
    norm = np.zeros(total, np.float32)
    for i in range(len(fr)):
        out[i * hop: i * hop + n] += fr[i]
        norm[i * hop: i * hop + n] += w * w
    out = out / np.maximum(norm, 1e-8)
    return out[n // 2: n // 2 + length]


def neural_dereverb(x, sr, model=None):
    """anvuew's dereverb_room (BS-RoFormer, 29 M params, GPL-3.0 weights; outputs are yours) as ONNX:
    8.7 s pieces every 4.35 s, 0.87 s fades, ends reflected, like Music-Source-Separation-Training's
    demix. 44.1 kHz mono in and out. Returns None if the model or onnxruntime isn't installed."""
    model = model or DEREVERB_ONNX
    if not os.path.exists(model) or sr != 44100:
        return None
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    if os.environ.get("DR_PROV", "cpu") == "cuda":
        import torch  # noqa: F401  (its wheels carry the CUDA libraries)
        getattr(ort, "preload_dlls", lambda: None)()
    sess = None
    provs = [["CUDAExecutionProvider"]] if os.environ.get("DR_PROV", "cpu") == "cuda" else [["CPUExecutionProvider"]]
    for prov in provs:
        try:
            sess = ort.InferenceSession(model, providers=[p for p in prov if p in ort.get_available_providers()])
            break
        except Exception:  # noqa: BLE001  (CoreML can refuse some graphs: plain CPU then)
            continue
    if sess is None:
        return None
    print("providers", sess.get_providers(), file=sys.stderr)
    C, step, fade = 384000, 192000, 38400
    border = C - step
    n0 = len(x)
    xp = np.pad(x.astype(np.float32), border, mode="reflect") if n0 > 2 * border else np.pad(x.astype(np.float32), border)
    win = np.ones(C, np.float32)
    win[:fade] = np.linspace(0, 1, fade)
    win[-fade:] = np.linspace(1, 0, fade)
    out = np.zeros(len(xp) + C, np.float32)
    cnt = np.zeros(len(xp) + C, np.float32)
    i = 0
    while i < len(xp):
        seg = xp[i:i + C]
        L = len(seg)
        if L < C:
            seg = np.pad(seg, (0, C - L), mode="reflect" if L > C // 2 + 1 else "constant")
        S = _stft_c(seg)
        inp = np.stack([S.real, S.imag])[None].astype(np.float32)
        o = sess.run(None, {"mix_spec": inp})[0][0]
        y = _istft_c(o[0] + 1j * o[1], C)
        w = win.copy()
        if i == 0:
            w[:fade] = 1
        if i + step >= len(xp):
            w[-fade:] = 1
        out[i:i + L] += (y * w)[:L]
        cnt[i:i + L] += w[:L]
        i += step
    out = out[: len(xp)] / np.maximum(cnt[: len(xp)], 1e-6)
    return out[border: border + n0]

if __name__ == "__main__":
    x, sr = sf.read(sys.argv[2], dtype="float32")
    t0 = time.time()
    y = neural_dereverb(x, sr, sys.argv[1])
    dt = time.time() - t0
    sf.write(sys.argv[3], y.astype(np.float32), sr, subtype="FLOAT")
    print(f"{len(x)/sr:.2f} s audio in {dt:.2f} s")
PYEOF
cat > "$WORK/clap_tags.py" <<'PYEOF'
"""Instrument / sound / mood words for a song (runs in .venv-vc): LAION CLAP general model
(laion/larger_clap_general, Apache-2.0, ~744 MB; the music variant gives the same answer for every input, downloaded once into engine/models/hf) scores the audio
against a list of plain descriptions. Only words come out; no names, nothing of the song is kept.

  clap_tags.py <audio>   -> prints {"tags": [...], "scores": {tag: score}}
"""
import json, os, sys, warnings

HERE = os.path.dirname(os.path.abspath(__file__))
warnings.simplefilter("ignore")

TAGS = [
    # instruments / sounds
    "distorted electric guitar", "clean electric guitar", "acoustic guitar", "piano", "dark piano", "synth pads",
    "synth lead", "808 bass", "sliding 808s", "heavy bass", "bass guitar", "trap hi-hats", "live rock drums",
    "boom bap drums", "punchy kick", "claps", "strings", "orchestral", "choir", "bells", "plucks",
    "vocal chops", "brass", "flute", "organ", "lo-fi texture", "vinyl crackle", "atmospheric pads",
    # vocals
    "aggressive rap vocals", "melodic rap vocals", "sung vocals", "emotional sung chorus", "screamed vocals",
    "auto-tuned vocals", "layered vocal harmonies", "whispered vocals", "ad-libs", "female vocals", "male vocals",
    # feel
    "dark", "aggressive", "energetic", "anthemic", "emotional", "sad", "melancholic", "uplifting", "chill",
    "dreamy", "hard-hitting", "cinematic", "gritty", "bouncy", "epic build-up", "heavy breakdown",
    # genre-feel (sound only)
    "rap rock", "trap", "drill", "emo rap", "pop punk", "alternative rock", "nu metal", "pop", "r&b",
    "hip hop", "edm", "lo-fi hip hop", "rock ballad",
]

# production effects: what CLAP hears -> the app's own effect it maps to (the chat can add those)
EFFECTS = {
    "heavy reverb on the vocals": "reverb", "vocal delay echoes": "echo", "auto-tuned vocals": "autotune",
    "telephone radio filtered vocals": "radio", "stuttered vocal edits": "stutter",
    "reverse reverb swells": "swell", "sidechain pumping": "beat_pump", "the beat drops out": "beat_dropout",
    "filter sweep build-up": "filter_build", "tape stop effect": "tape_stop", "doubled vocals": "double",
    "stacked vocal harmonies": "ai_harmonies", "risers and impacts": "riser", "vocals panning left and right": "pan",
    "distorted vocals": "distorted vocals", "pitched down vocals": "pitched down vocals",
}


def main():
    path = sys.argv[1]
    os.environ.setdefault("HF_HOME", os.path.join(HERE, "models", "hf"))
    import librosa, numpy as np, torch
    from transformers import ClapModel, ClapProcessor
    name = "laion/larger_clap_general"
    dev = os.environ.get("CL_DEV", "cpu")
    model = ClapModel.from_pretrained(name).eval().to(dev)
    proc = ClapProcessor.from_pretrained(name)
    y, sr = librosa.load(path, sr=48000, mono=True)
    n = len(y)
    win = 10 * sr
    starts = [int(n * f) for f in (0.2, 0.45, 0.7)] if n > 3 * win else [0]
    clips = [y[s:s + win] for s in starts if len(y[s:s + win]) > sr]
    with torch.no_grad():
        names = TAGS + list(EFFECTS)
        t = proc(text=[f"a song with {x}" for x in names], return_tensors="pt", padding=True)
        te = model.get_text_features(**t.to(dev))
        a = proc(audios=clips, sampling_rate=sr, return_tensors="pt")
        ae = model.get_audio_features(**a.to(dev))
        te = te / te.norm(dim=-1, keepdim=True)
        ae = ae / ae.norm(dim=-1, keepdim=True)
        s = (ae @ te.T).mean(0).cpu().numpy()
    z = (s - s.mean()) / (s.std() + 1e-9)
    nt = len(TAGS)
    order = [i for i in np.argsort(-z) if i < nt]
    tags = [TAGS[i] for i in order[:10] if z[i] > 1.0][:8]
    # effects scored against the same pool; effects are guesses; the catalog profile only keeps ones heard in 3+ songs
    fx_order = [i for i in np.argsort(-z) if i >= nt]
    effects = []
    for i in fx_order:
        e = EFFECTS[names[i]]
        if z[i] > 1.0 and e not in effects:
            effects.append(e)
    print(json.dumps({"tags": tags, "effects": effects[:6],
                      "scores": {names[i]: round(float(z[i]), 2) for i in np.argsort(-z)[:20]}}), flush=True)


if __name__ == "__main__":
    main()
PYEOF

# test inputs: a 20 s reverberant voice-like signal at 44.1 kHz; a 25 s song-like signal at 48 kHz and it three times
"$PY" - "$WORK" <<'PYEOF'
import sys, numpy as np, soundfile as sf
w = sys.argv[1]; rng = np.random.default_rng(1)
sr = 44100; t = np.arange(20 * sr) / sr
f0 = 140 + 30 * np.sin(2 * np.pi * 0.3 * t)
ph = 2 * np.pi * np.cumsum(f0) / sr
v = sum(np.sin(h * ph) / h for h in range(1, 12)) * (0.5 + 0.5 * np.sin(2 * np.pi * 2.5 * t) ** 2)
v *= (np.sin(2 * np.pi * 0.25 * t) > -0.3)
ir = rng.standard_normal(int(0.6 * sr)) * np.exp(-np.arange(int(0.6 * sr)) / (0.12 * sr)); ir[0] = 4
y = np.convolve(v, ir)[: len(v)]; y = 0.5 * y / abs(y).max()
sf.write(w + "/voice20.wav", y.astype(np.float32), sr, subtype="FLOAT")
sr = 48000; n = 25 * sr; t = np.arange(n) / sr; x = np.zeros(n)
notes = [220, 277.18, 329.63, 440, 392, 349.23, 293.66, 261.63]
for i in range(50):
    f = notes[i % 8]; s = i * sr // 2; e = min(n, s + sr // 2); tt = t[s:e] - t[s]
    x[s:e] += sum(0.15 / h * np.exp(-3 * tt) * np.sin(2 * np.pi * f * h * tt) for h in range(1, 6))
    b = min(e, s + 4000)
    x[s:b] += (0.3 if i % 2 == 0 else 0.15) * rng.standard_normal(b - s) * np.exp(-np.arange(b - s) / 600)
x += 0.2 * np.sin(2 * np.pi * 55 * t) * (np.sin(2 * np.pi * 2 * t) > 0)
x = (0.8 * x / abs(x).max()).astype(np.float32)
sf.write(w + "/song25.wav", x, sr, subtype="FLOAT"); sf.write(w + "/song75.wav", np.concatenate([x, x, x]), sr, subtype="FLOAT")
PYEOF


for s in 20 180; do
    "$PY" - "$WORK" "$s" <<'PYEOF'
import sys, numpy as np, soundfile as sf
w, s = sys.argv[1], int(sys.argv[2]); sr = 44100; rng = np.random.default_rng(s); t = np.arange(s * sr) / sr
x = np.zeros((len(t), 2))
notes = [220, 277.18, 329.63, 440, 392, 349.23, 293.66, 261.63]
for i in range(2 * s):
    f = notes[i % 8]; a = i * sr // 2; e = min(len(t), a + sr // 2); tt = t[a:e] - t[a]
    for c in range(2):
        x[a:e, c] += sum(0.12 / h * np.exp(-3 * tt) * np.sin(2 * np.pi * f * h * tt + c) for h in range(1, 6))
        b = min(e, a + 4000); x[a:b, c] += (0.25 if i % 2 == 0 else 0.12) * rng.standard_normal(b - a) * np.exp(-np.arange(b - a) / 600)
x += 0.15 * np.sin(2 * np.pi * 55 * t)[:, None]
sf.write(f"{w}/mix{s}.wav", (0.8 * x / abs(x).max()).astype(np.float32), sr, subtype="PCM_16")
PYEOF
done
cat > "$WORK/torch_demucs.py" <<'PYEOF'
# htdemucs in PyTorch as `ail-llm demucs` runs it: one shift of seed 0, overlap 0.25, no input normalization.
import os, random, sys, time, soundfile as sf, torch
from demucs.pretrained import get_model
from demucs.apply import apply_model
random.seed(0)
model = get_model("htdemucs").eval()
x, sr = sf.read(sys.argv[1], dtype="float32", always_2d=True)
t0 = time.time()
with torch.no_grad():
    y = apply_model(model, torch.from_numpy(x.T)[None], device="cuda", shifts=1, overlap=0.25)[0].cpu().numpy()
print(f"{len(x) / sr:.1f} s audio in {time.time() - t0:.2f} s")
os.makedirs(sys.argv[2], exist_ok=True)
for name, s in zip(model.sources, y):
    sf.write(f"{sys.argv[2]}/{name}.wav", s.T, sr, subtype="FLOAT")
PYEOF

timed() { # label outfile cmd...   (wall, peak host RSS, peak GPU memory)
    local label="$1" out="$2"; shift 2
    "$PY" - "$out" "$@" <<'PYEOF' | sed "s#^#$label: #" | tee -a "$RES/summary.txt"
import sys, subprocess, time, resource, threading
def used():
    try: return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()[0])
    except Exception: return 0
base = used(); peak = [base]; done = threading.Event()
def watch():
    while not done.wait(0.1): peak[0] = max(peak[0], used())
w = threading.Thread(target=watch); w.start()
t = time.time(); p = subprocess.run(sys.argv[2:], stdout=open(sys.argv[1], "w"), stderr=subprocess.STDOUT)
t = time.time() - t; done.set(); w.join()
r = resource.getrusage(resource.RUSAGE_CHILDREN)
notes = [l.strip()[:200] for l in open(sys.argv[1], errors="replace") if any(k in l for k in ("on the CPU", "plain kernels", "Error", "error", "providers"))]
print("%.2f s wall, %d MB peak host, %d MB GPU over idle, exit %d %s" % (t, r.ru_maxrss // 1024, peak[0] - base, p.returncode, " | ".join(notes[:3])))
PYEOF
}
for run in 1 2 3; do
    log "== run $run"
    for s in 20 180; do
        timed "demucs $s s ail-llm --gpu" "$RES/dm-ail-$s.txt" "$LLM" demucs "$DM" "$WORK/mix$s.wav" --gpu -o "$RES/dm-ail-$s"
        timed "demucs $s s PyTorch CUDA" "$RES/dm-torch-$s.txt" "$PY" "$WORK/torch_demucs.py" "$WORK/mix$s.wav" "$RES/dm-torch-$s"
        log "   inside: ail $(grep -h '^demucs:' "$RES/dm-ail-$s.txt" | tail -1) | torch $(tail -1 "$RES/dm-torch-$s.txt")"
    done
    for song in song25 song75; do
        timed "clap $song ail-llm --gpu" "$RES/cl-ail-$song.txt" "$LLM" clap "$CM" "$WORK/$song.wav" --gpu
        timed "clap $song PyTorch CUDA" "$RES/cl-torch-$song.txt" env CL_DEV=cuda HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PY" "$WORK/clap_tags.py" "$WORK/$song.wav"
        log "   $(grep -h '^load ' "$RES/cl-ail-$song.txt")"
    done
    timed "dereverb ail-llm --gpu" "$RES/dr-ail.txt" "$LLM" dereverb "$DR" "$WORK/voice20.wav" "$RES/dr-ail.wav" --gpu
    timed "dereverb onnxruntime CUDA" "$RES/dr-ortg.txt" env DR_PROV=cuda "$PY" "$WORK/engine_dereverb.py" "$DR" "$WORK/voice20.wav" "$RES/dr-ortg.wav"
    timed "dereverb onnxruntime CPU" "$RES/dr-ort.txt" env DR_PROV=cpu "$PY" "$WORK/engine_dereverb.py" "$DR" "$WORK/voice20.wav" "$RES/dr-ort.wav"
    log "   $(grep -h 'piece' "$RES/dr-ail.txt" | tail -1)"
done
log "== the CPU paths once"
timed "demucs 20 s ail-llm CPU" "$RES/dm-cpu.txt" "$LLM" demucs "$DM" "$WORK/mix20.wav" -o "$RES/dm-cpu"
timed "dereverb ail-llm CPU" "$RES/dr-cpu.txt" "$LLM" dereverb "$DR" "$WORK/voice20.wav" "$RES/dr-cpu.wav"
timed "clap song75 ail-llm CPU" "$RES/cl-cpu.txt" "$LLM" clap "$CM" "$WORK/song75.wav"
"$PY" - "$RES" <<'PYEOF' 2>&1 | tee -a "$RES/summary.txt"
import sys, json, numpy as np, soundfile as sf
r = sys.argv[1]
def snr(a, b):
    a, b = sf.read(a)[0], sf.read(b)[0]; n = min(len(a), len(b)); d = a[:n] - b[:n]
    return 10 * np.log10((b[:n] ** 2).sum() / max((d ** 2).sum(), 1e-30))
for s in (20, 180):
    for n in ("drums", "bass", "other", "vocals"):
        try: print(f"  demucs {s} s {n}: {snr(f'{r}/dm-ail-{s}/{n}.wav', f'{r}/dm-torch-{s}/{n}.wav'):.1f} dB against PyTorch")
        except Exception as e: print("  demucs compare:", e)
for n, o in (("ortg", "onnxruntime CUDA"), ("ort", "onnxruntime CPU")):
    try: print(f"  dereverb against {o}: {snr(f'{r}/dr-ail.wav', f'{r}/dr-{n}.wav'):.1f} dB")
    except Exception as e: print("  dereverb compare:", e)
def last(p):
    for l in reversed(open(p).read().splitlines()):
        if l.startswith("{"): return json.loads(l)
for song in ("song25", "song75"):
    a, t = last(f"{r}/cl-ail-{song}.txt"), last(f"{r}/cl-torch-{song}.txt")
    if a is None or t is None: print("  clap: missing output"); continue
    print(f"  clap {song}: same tags {a['tags'] == t['tags']}, max score diff {max(abs(a['scores'].get(k, 99) - v) for k, v in t['scores'].items()):.2f}")
PYEOF
log "== demucs by kernel (one segment, each job run alone)"
DM_PROF=kernels "$LLM" demucs "$DM" "$WORK/mix20.wav" --gpu -o "$RES/dm-prof" 2>&1 | grep -E "jobs|ms|plain|CPU" | head -40 | tee -a "$RES/summary.txt"
log "done: $RES/summary.txt"
