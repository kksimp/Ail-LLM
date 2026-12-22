#!/usr/bin/env bash
# Lane ace-vae, PC job (WSL2, RTX 3070 + Ryzen 9 5900X), 2026-12-22: the music VAE's encoder on the GPU (Ail-LLM PR 600)
# against our CPU path and acestep.cpp's CUDA build, and the decoder again at AIL's current pin. Reuses ~/ail-work/ace-vae-gpu.
# Book: 12 cores, 3 GB, the GPU, about 15 minutes with the builds. Deletes only its own WAVs and latents.
# Run: bash pc-vae-enc.sh from anywhere in WSL2. VAE=/path/vae-BF16.gguf (default: downloads it once). Folder-local only.
set -uo pipefail
WORK="${WORK:-$HOME/ail-work/ace-vae-gpu}"
AIL_BRANCH="${AIL_BRANCH:-9e15c9f5b2ea2a023429b766a924b49acade22b3}"  # Ail-LLM main's pin
LLM_BRANCH="${LLM_BRANCH:-b6cb0572b16cd0d1dd8f1ff6d4fefaf3d89fe45a}"  # Ail-LLM PR 600
CASES="${CASES:-10 180}"
THREADS="${THREADS:-12}"
STAMP="$(date -u +%Y%m%dT%H%MZ)"
RES="$WORK/results-vae-$STAMP"
mkdir -p "$WORK" "$RES"
log() { echo "[$(date +%T)] $*" | tee -a "$RES/summary.txt"; }
export AIL_FIX=0
log "host $(hostname), $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || echo 'no nvidia-smi')"
python3 -c 'import numpy' 2>/dev/null || { python3 -m venv "$WORK/venv" && "$WORK/venv/bin/pip" -q install numpy; }
PY=python3; [ -x "$WORK/venv/bin/python" ] && PY="$WORK/venv/bin/python"
if [ -z "${VAE:-}" ]; then
    VAE="$WORK/vae-BF16.gguf"
    [ -f "$HOME/ail-work/ace-vae/vae-BF16.gguf" ] && VAE="$HOME/ail-work/ace-vae/vae-BF16.gguf"
fi
[ -f "$VAE" ] || curl -sL -o "$VAE" https://huggingface.co/Serveurperso/ACE-Step-1.5-GGUF/resolve/main/vae-BF16.gguf
log "vae $VAE ($(stat -c %s "$VAE") bytes)"

# AIL at the PR branch
[ -d "$WORK/ail/.git" ] || git clone -q https://github.com/kksimp/ail "$WORK/ail"
git -C "$WORK/ail" fetch -q origin "$AIL_BRANCH" && git -C "$WORK/ail" checkout -q --detach FETCH_HEAD
(cd "$WORK/ail" && ./ail version) >"$RES/ail-build.log" 2>&1 || { log "ail build FAILED"; tail -20 "$RES/ail-build.log"; exit 1; }
log "ail $(git -C "$WORK/ail" rev-parse --short HEAD)"
# Ail-LLM at the --gpu branch, built with that AIL
[ -d "$WORK/Ail-LLM/.git" ] || git clone -q https://github.com/kksimp/Ail-LLM "$WORK/Ail-LLM"
git -C "$WORK/Ail-LLM" fetch -q origin "$LLM_BRANCH" && git -C "$WORK/Ail-LLM" checkout -q --detach FETCH_HEAD
(cd "$WORK/Ail-LLM" && AIL="$WORK/ail/ail" ./run.sh build) >"$RES/llm-build.log" 2>&1 || { log "ail-llm build FAILED"; tail -30 "$RES/llm-build.log"; exit 1; }
LLM="$WORK/Ail-LLM/build/ail-llm"
log "ail-llm $(git -C "$WORK/Ail-LLM" rev-parse --short HEAD)"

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
export ACE_THREADS="$THREADS"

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
for secs in $CASES; do
    nt=$((secs * 25 + (secs == 10 ? 6 : 0)))
    lat="$RES/lat$secs.vae"; wav="$RES/in-$secs.wav"
    "$PY" -c "
import numpy as np; rng = np.random.default_rng(7); t = np.arange($nt)[:, None]
x = 0.8 * np.sin(t * (0.05 + 0.002 * np.arange(64))[None, :]) + 0.3 * rng.standard_normal(($nt, 64))
x.astype('<f4').tofile('$lat')"
    log "== $secs s"
    for r in 1 2 3; do
        AIL_GPU=cuda timed "decode --gpu cuda" "$LLM" ace vae decode "$VAE" "$lat" "$wav" --chunk 256 --overlap 32 --format wav32 --gpu
    done
    for r in 1 2 3; do
        AIL_GPU=cuda timed "encode --gpu cuda" "$LLM" ace vae encode "$VAE" "$wav" "$RES/gpu-$secs.lat" --chunk 256 --overlap 32 --gpu
        AIL_GPU=cuda AIL_VAE_GPU_ECHUNK=512 timed "encode --gpu cuda, 512-frame windows" "$LLM" ace vae encode "$VAE" "$wav" "$RES/gpu512-$secs.lat" --chunk 256 --overlap 32 --gpu
        cp "$wav" "$RES/ace-$secs.wav"
        timed "acestep.cpp encode" "$ACEB/neural-codec" --vae "$VAE" --encode -i "$RES/ace-$secs.wav" -o "$RES/ace-$secs.lat" --vae-chunk 256 --vae-overlap 32
    done
    timed "encode CPU t$THREADS" "$LLM" ace vae encode "$VAE" "$wav" "$RES/cpu-$secs.lat" --chunk 256 --overlap 32
    "$PY" - "$RES" "$secs" <<'PY' | tee -a "$RES/summary.txt"
import sys, os, numpy as np
d, s = sys.argv[1:]
r = np.fromfile('%s/cpu-%s.lat' % (d, s), '<f4').astype(float)
for n in ('gpu', 'gpu512', 'ace'):
    p = '%s/%s-%s.lat' % (d, n, s)
    if os.path.exists(p):
        a = np.fromfile(p, '<f4').astype(float); k = min(len(a), len(r)); e = a[:k] - r[:k]
        print('  %s against our CPU: %d and %d numbers, %.1f dB' % (n, len(a), len(r), 10 * np.log10((r[:k] ** 2).sum() / max((e ** 2).sum(), 1e-30))))
PY
    rm -f "$RES"/*.wav "$RES"/*.lat "$RES"/*.vae
done
log "done; results in $RES"
