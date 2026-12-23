#!/usr/bin/env bash
# Lane ace-vae, PC job (WSL2, RTX 3070), 2026-12-23: the music VAE and the voice converter's vocoder on the card's tensor
# cores (new) against the same build with std.gpu.conv (old), acestep.cpp's CUDA build and PyTorch.
# Book: the GPU, 6 cores for the build, 6 GB, about 25 minutes. Reuses ~/ail-work/ace-vae-gpu, and small-audio-gpu's PyTorch
# where it is there (else it makes a folder-local one, about 6 GB). Downloads the vocoder's public checkpoint (489 MB).
# Deletes only the WAVs and latents it wrote. PARTS="build vae voc" picks parts.
set -uo pipefail
WORK="${WORK:-$HOME/ail-work/ace-vae-gpu}"
AIL_REF=9e15c9f5b2ea2a023429b766a924b49acade22b3   # Ail-LLM main's pin
LLM_REF="${LLM_REF:-947bad4c943449eed4e4fc892b681ea784bed709}"
PARTS="${PARTS:-build vae voc}"
RES="$WORK/results-tc-$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$WORK" "$RES"
log() { echo "[$(date +%T)] $*" | tee -a "$RES/summary.txt"; }
export AIL_FIX=0 AIL_GPU=cuda
log "host $(hostname), $(nvidia-smi --query-gpu=name,driver_version,memory.used,utilization.gpu --format=csv,noheader 2>/dev/null)"
python3 -c 'import numpy' 2>/dev/null || [ -x "$WORK/venv/bin/python" ] || { python3 -m venv "$WORK/venv" && "$WORK/venv/bin/pip" -q install numpy; }
PY=python3; [ -x "$WORK/venv/bin/python" ] && PY="$WORK/venv/bin/python"
VAE="$WORK/vae-BF16.gguf"; [ -f "$HOME/ail-work/ace-vae/vae-BF16.gguf" ] && VAE="$HOME/ail-work/ace-vae/vae-BF16.gguf"
[ -f "$VAE" ] || curl -sfL -o "$VAE" https://huggingface.co/Serveurperso/ACE-Step-1.5-GGUF/resolve/main/vae-BF16.gguf
LLM="$WORK/Ail-LLM/build/ail-llm"
if [[ " $PARTS " == *" build "* ]]; then
    git -C "$WORK/ail" fetch -q origin "$AIL_REF" && git -C "$WORK/ail" checkout -q --detach "$AIL_REF" || { log "no AIL $AIL_REF"; exit 1; }
    git -C "$WORK/Ail-LLM" fetch -q origin "$LLM_REF" && git -C "$WORK/Ail-LLM" checkout -q --detach "$LLM_REF" || { log "no $LLM_REF"; exit 1; }
    (cd "$WORK/Ail-LLM" && AIL="$WORK/ail/ail" ./run.sh build) >"$RES/llm-build.log" 2>&1 || { log "build FAILED"; tail -30 "$RES/llm-build.log"; exit 1; }
fi
log "ail-llm $(git -C "$WORK/Ail-LLM" rev-parse --short HEAD), ail $(git -C "$WORK/ail" rev-parse --short HEAD)"

# acestep.cpp de858d8: CUDA build when nvcc exists, else CPU (with the ACE_THREADS patch)
ACE="$WORK/acestep.cpp"
[ -d "$ACE/.git" ] || git clone -q https://github.com/ServeurpersoCom/acestep.cpp "$ACE"
git -C "$ACE" checkout -q de858d8 && git -C "$ACE" submodule update -q --init
grep -q ACE_THREADS "$ACE/src/backend.h" || sed -i '/^static int backend_cpu_n_threads(void) {$/a\    if (const char * e = getenv("ACE_THREADS")) { return atoi(e); }' "$ACE/src/backend.h"
NVCC="$(command -v nvcc || ls /usr/local/cuda/bin/nvcc 2>/dev/null || true)"
if [ -n "$NVCC" ]; then ACEB="$ACE/build-cuda"; ACEFLAGS="-DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER=$NVCC -DCMAKE_CUDA_ARCHITECTURES=86"; else ACEB="$ACE/build"; ACEFLAGS="-DGGML_NATIVE=ON"; fi
if [ ! -x "$ACEB/neural-codec" ]; then
    cmake -S "$ACE" -B "$ACEB" -DCMAKE_BUILD_TYPE=Release $ACEFLAGS >"$RES/ace-cmake.log" 2>&1
    cmake --build "$ACEB" -j 6 --target neural-codec >"$RES/ace-build.log" 2>&1 || log "acestep build failed (see ace-build.log)"
fi
log "acestep.cpp: $([ -n "$NVCC" ] && echo "CUDA build ($NVCC)" || echo "CPU build (no nvcc here)")"
export ACE_THREADS="${THREADS:-12}"

timed() { # label cmd...
    local label="$1"; shift
    "$PY" - "$@" <<'PY' | sed "s#^#$label: #" | tee -a "$RES/summary.txt"
import sys, subprocess, time, resource
t = time.time(); p = subprocess.run(sys.argv[1:], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
r = resource.getrusage(resource.RUSAGE_CHILDREN)
out = p.stdout.decode(errors='replace').strip().splitlines()
print('%.2f s wall, %d MB peak RSS, exit %d | %s' % (time.time() - t, r.ru_maxrss // 1024, p.returncode, ' / '.join(out[-3:])))
PY
}
snr() { "$PY" - "$@" <<'PY' 2>&1 | tee -a "$RES/summary.txt" || true
import sys, numpy as np, struct
def rd(p):
    b = open(p, 'rb').read(); fmt = struct.unpack('<H', b[20:22])[0]; i = b.find(b'data') + 8
    return np.frombuffer(b[i:], '<f4' if fmt == 3 else '<i2').astype(np.float64)
a, r = rd(sys.argv[1]), rd(sys.argv[2]); n = min(len(a), len(r)); d = a[:n] - r[:n]
print('  %s vs %s: %d vs %d samples, SNR %.1f dB, max abs %.3g' % (sys.argv[1].split('/')[-1], sys.argv[2].split('/')[-1], len(a), len(r),
      10 * np.log10((r[:n] ** 2).sum() / max((d ** 2).sum(), 1e-30)), abs(d).max()))
PY
}

D="--chunk 256 --overlap 32"
if [[ " $PARTS " == *" vae "* ]]; then
for secs in 10 180; do
    nt=$((secs * 25 + (secs == 10 ? 6 : 0))); lat="$RES/lat$secs.vae"
    "$PY" -c "
import numpy as np; rng = np.random.default_rng(7); t = np.arange($nt)[:, None]
x = 0.8 * np.sin(t * (0.05 + 0.002 * np.arange(64))[None, :]) + 0.3 * rng.standard_normal(($nt, 64))
x.astype('<f4').tofile('$lat')"
    log "== VAE, $secs s"
    # the driver compiles a kernel at its first run: one run of each aside
    for k in conv 64x128 half 128x128 half128x128; do AIL_VAE_GPU_MM=$k "$LLM" ace vae decode "$VAE" "$lat" "$RES/dec-$k.wav" $D --format wav32 --gpu >"$RES/warm-$k.log" 2>&1; done
    for r in 1 2 3; do
        for k in conv 64x128 128x128 half half128x128; do AIL_VAE_GPU_MM=$k timed "decode $k" "$LLM" ace vae decode "$VAE" "$lat" "$RES/dec-$k.wav" $D --format wav32 --gpu; done
        timed "decode acestep.cpp" "$ACEB/neural-codec" --vae "$VAE" --decode -i "$lat" -o "$RES/dec-ace.wav" --format wav32 --vae-chunk 256 --vae-overlap 32
    done
    for k in 64x128 128x128 half half128x128 ace; do snr "$RES/dec-$k.wav" "$RES/dec-conv.wav"; done
    for r in 1 2 3; do
        for k in conv 64x128 128x128 half half128x128; do AIL_VAE_GPU_MM=$k timed "encode $k" "$LLM" ace vae encode "$VAE" "$RES/dec-conv.wav" "$RES/enc-$k.lat" $D --gpu; done
        timed "encode acestep.cpp" "$ACEB/neural-codec" --vae "$VAE" --encode -i "$RES/dec-conv.wav" -o "$RES/enc-ace.lat" --vae-chunk 256 --vae-overlap 32
    done
    "$PY" - "$RES" <<'PY' | tee -a "$RES/summary.txt"
import sys, os, numpy as np
r = np.fromfile(sys.argv[1] + '/enc-conv.lat', '<f4').astype(float)
for n in ('64x128', '128x128', 'half', 'half128x128', 'ace'):
    p = '%s/enc-%s.lat' % (sys.argv[1], n)
    if os.path.exists(p):
        a = np.fromfile(p, '<f4').astype(float); k = min(len(a), len(r))
        print('  encode %s against conv: %d and %d numbers, %.1f dB' % (n, len(a), len(r), 10 * np.log10((r[:k] ** 2).sum() / max(((a[:k] - r[:k]) ** 2).sum(), 1e-30))))
PY
done
log "== VAE, 180 s: the windows' times, then every job alone"
for k in conv 64x128 half; do for d in decode encode; do
    in="$lat"; o="$RES/p.wav"; [ $d = encode ] && { in="$RES/dec-conv.wav"; o="$RES/p.lat"; }
    log "$d $k: $(AIL_VAE_TIME=1 AIL_VAE_GPU_MM=$k "$LLM" ace vae $d "$VAE" "$in" "$o" $D --gpu 2>&1 | grep window | grep -oE '[0-9]+ ms' | tr '\n' ' ')"
    AIL_VAE_TIME=gpu AIL_VAE_GPU_MM=$k "$LLM" ace vae $d "$VAE" "$in" "$o" $D --gpu 2>&1 | awk '/^vaejob/{k=$4" "$5" "$6" "$7; t[k]+=$2; n[k]++; s+=$2} END{for(k in t) printf "  %.1f ms, %d jobs: %s\n", t[k]/1000, n[k], k; printf "  %.1f ms: all jobs\n", s/1000}' | sort -rn | head -14 | tee -a "$RES/summary.txt"
done; done
rm -f "${RES:?}"/*.wav "${RES:?}"/*.lat "${RES:?}"/*.vae
fi

if [[ " $PARTS " == *" voc "* ]]; then
V="$WORK/voc"; mkdir -p "$V/src/alias_free_activation/torch" "$V/dump"
SA="$HOME/ail-work/small-audio-gpu/venv/bin/python"; TP="$WORK/venv-torch/bin/python"
[ -x "$SA" ] && "$SA" -c 'import torch, librosa, safetensors; assert torch.cuda.is_available()' 2>/dev/null && TP="$SA"
[ -x "$TP" ] || { python3 -m venv "$WORK/venv-torch" && "$TP" -m pip -q install torch librosa safetensors huggingface_hub >"$RES/pip.log" 2>&1 || log "pip failed: $(tail -1 "$RES/pip.log")"; }
for f in bigvgan.py activations.py utils.py env.py meldataset.py config.json bigvgan_generator.pt alias_free_activation/torch/__init__.py alias_free_activation/torch/act.py alias_free_activation/torch/filter.py alias_free_activation/torch/resample.py; do
    [ -s "$V/src/$f" ] || curl -sfL -o "$V/src/$f" "https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x/resolve/main/$f" || log "no $f"
done
cat >"$V/voc.py" <<'PY'
# The weights as ail-llm reads them, a 10 s clip's mels and PyTorch's waveforms (single precision, CPU), then PyTorch on the card.
import sys, os, json, time, types, numpy as np, torch
W = sys.argv[1]; sys.path.insert(0, W + '/src')
for m in ('matplotlib', 'matplotlib.pylab', 'matplotlib.pyplot', 'tqdm'):  # only for its plots and training
    try: __import__(m)
    except ImportError:
        s = types.ModuleType(m); s.use = lambda *a, **k: None; s.tqdm = lambda x, **k: x; s.pylab = s.pyplot = s; sys.modules[m] = s
import bigvgan
from meldataset import mel_spectrogram
from env import AttrDict
from safetensors.torch import save_file
h = AttrDict(json.load(open(W + '/src/config.json'))); bv = bigvgan.BigVGAN(h, use_cuda_kernel=False)
bv.load_state_dict(torch.load(W + '/src/bigvgan_generator.pt', map_location='cpu', weights_only=True)['generator']); bv.remove_weight_norm(); bv.eval()
def pieces(mel, size=96, ov=12, hop=512):
    T = mel.size(-1); o = []
    for a in range(0, T, size):
        b = min(T, a + size); lo, hi = max(0, a - ov), min(T, b + ov)
        o.append(bv(mel[..., lo:hi])[..., (a - lo) * hop:(b - lo) * hop].cpu())
    return torch.cat(o, -1)
with torch.no_grad():
    if not os.path.exists(W + '/dump/wav_pieces.f32'):
        save_file({'voc.' + k: v.detach().float().contiguous().clone() for k, v in bv.state_dict().items()}, W + '/voc.safetensors')
        n = 440832; t = np.arange(n) / 44100; ph = 2 * np.pi * np.cumsum(220 * 2 ** (np.sin(np.pi * t) * 0.5)) / 44100
        x = sum(np.sin(k * ph) / k for k in range(1, 12)) * 0.2 + np.random.default_rng(0).standard_normal(n) * 0.01
        mel = mel_spectrogram(torch.tensor(x, dtype=torch.float32)[None], 2048, 128, 44100, 512, 2048, 0, None, center=False)
        for name, v in (('vc_mel', mel), ('wav', bv(mel)), ('wav_pieces', pieces(mel))): v.numpy().astype(np.float32).tofile('%s/dump/%s.f32' % (W, name))
    if not torch.cuda.is_available(): sys.exit('Error: PyTorch %s sees no card' % torch.__version__)
    mel = torch.tensor(np.fromfile(W + '/dump/vc_mel.f32', np.float32).reshape(1, 128, -1)).cuda(); bv = bv.cuda()
    for name, f in (('whole', lambda: bv(mel).cpu()), ('pieces', lambda: pieces(mel))):
        ts = []
        for r in range(4):
            torch.cuda.synchronize(); t = time.time(); y = f(); ts.append((time.time() - t) * 1000)
        w = np.fromfile(W + '/dump/wav%s.f32' % ('' if name == 'whole' else '_pieces'), np.float32); y = y.numpy().ravel()
        print('PyTorch %s, %s: ms %s, %.1f dB, card %d MB' % (torch.__version__, name, ' '.join('%.0f' % v for v in ts), 10 * np.log10((w ** 2).sum() / ((w - y) ** 2).sum()), torch.cuda.max_memory_reserved() / 1e6))
PY
log "== vocoder, 10 s clip"
"$TP" "$V/voc.py" "$V" >"$RES/torch.log" 2>&1; grep -E '^PyTorch|Error' "$RES/torch.log" | tee -a "$RES/summary.txt"
for r in 0 1 2 3; do for k in conv 96 128 half; do
    L="$RES/voc-$k-$r.log"; SV_GPU_MM=$k SV_GPU_ONLY=1 "$LLM" seedvc voc "$V/voc.safetensors" "$V/dump" --gpu >"$L" 2>&1
    [ $r = 0 ] || log "$k: load $(sed -nE 's/^vocoder on .* load ([0-9]+) ms/\1/p' "$L") ms, whole $(sed -nE 's/^wav on the GPU, .*: ([0-9]+) ms/\1/p' "$L" | tail -1) ms, pieces $(sed -nE 's/^wav_pieces on the GPU, .*: ([0-9]+) ms/\1/p' "$L" | tail -1) ms, $(grep -oE '[0-9.]+ dB' "$L" | tr '\n' ' ')$(grep -iE 'not compile|rror|seedvc:' "$L" | head -2)"
done; done
for k in conv 96; do
    log "vocoder $k, every job alone (the clip whole and in pieces, twice each)"
    SV_PROF=gpu SV_GPU_MM=$k SV_GPU_ONLY=1 "$LLM" seedvc voc "$V/voc.safetensors" "$V/dump" --gpu 2>&1 | awk '/^vocjob/{k=$4; for(i=5;i<=NF;i++) k=k" "$i; t[k]+=$2; n[k]++} END{for(k in t) printf "  %.0f ms, %d jobs: %s\n", t[k]/1000, n[k], k}' | sort -rn | head -20 | tee -a "$RES/summary.txt"
done
fi
log "done; $RES"
