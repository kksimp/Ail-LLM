#!/usr/bin/env bash
# Lane demucs, Mac job (M2): ail-llm `demucs` (CPU) against demucs-mlx exactly as the engine runs it
# (`demucs-mlx -n htdemucs -b 1 --seed 0`, GPU, its default fp16 attention) and with --attention fp32.
# Uses only files already on the Mac: the engine's demucs-mlx (engine/.venv-llm), its weight file
# (~/.cache/demucs-mlx/htdemucs.safetensors; ail-llm reads the same file) and a song from engine/outputs.
# Inputs: the song as it is (48 kHz: each side resamples its own way), its 44.1 kHz copy by afconvert (the model alone),
# and the copy's first 20 s. Quiet-Mac rule: waits for no mac-gate and load under 3; two runs each; work on the internal disk.
# Usage: bash mac-run.sh [BRANCH] [SONG.wav]   (result: ~/ail-train-work/music-demucs/result-HOST-DATE.md, also copied next to this script)
set -euo pipefail
branch="${1:-claude/project-thread-42egli}"
here="$(cd "$(dirname "$0")" && pwd)"
ENGINE="${ENGINE:-$HOME/Documents/Projects/music/engine}"
w="$HOME/ail-train-work/music-demucs"; mkdir -p "$w"; cd "$w"
log() { echo "[$(date -u +%H:%M:%S)] $*" >&2; }
quiet() {
  while pgrep -f mac-gate >/dev/null 2>&1 || [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -ge 3 ]; do
    log "waiting for a quiet Mac (load $(sysctl -n vm.loadavg))"; sleep 60
  done
}
dmx="$ENGINE/.venv-llm/bin/demucs-mlx"; py="$ENGINE/.venv-llm/bin/python"
[ -x "$dmx" ] || { log "no demucs-mlx at $dmx"; exit 1; }
m="${DEMUCS_MLX_CACHE_DIR:-$HOME/.cache/demucs-mlx}/htdemucs.safetensors"
[ -s "$m" ] || m=$(find "$HOME/.cache" -name htdemucs.safetensors 2>/dev/null | head -1)
[ -s "$m" ] || { log "no htdemucs.safetensors in ~/.cache (run demucs-mlx once)"; exit 1; }
cp -n "$m" "$w/htdemucs.safetensors"; m="$w/htdemucs.safetensors"
song="${2:-}"
[ -n "$song" ] || song=$(find "$ENGINE/outputs" -name '*.wav' -size +20M 2>/dev/null | grep -v -e '/stems/' -e 'vocals' -e 'drums' -e 'bass' -e 'other' | head -1)
[ -s "$song" ] || { log "no song .wav found under $ENGINE/outputs"; exit 1; }
cp "$song" "$w/song.wav"
afconvert -f WAVE -d LEI24@44100 "$w/song.wav" "$w/song441.wav"
$py - <<'PY'
import wave
r = wave.open("song441.wav")
p = r.getparams(); n = min(p.nframes, 20 * 44100)
o = wave.open("song441_20s.wav", "wb"); o.setparams(p); o.writeframes(r.readframes(n)); o.close()
PY
if [ ! -d Ail-LLM/.git ]; then git clone -q https://github.com/kksimp/Ail-LLM; fi
git -C Ail-LLM fetch -q origin "$branch" && git -C Ail-LLM checkout -q -B lane FETCH_HEAD
log "building ail-llm $(git -C Ail-LLM rev-parse --short HEAD)"; (cd Ail-LLM && ./run.sh build >/dev/null 2>&1)
cat > snr.py <<'PY'
import sys, wave, numpy as np
def rd(p):
    r = wave.open(p); b = r.readframes(r.getnframes()); w = r.getsampwidth()
    x = np.frombuffer(b, dtype="<i2").astype(np.float64) / 32768 if w == 2 else np.frombuffer(b, dtype="<f4").astype(np.float64)
    return x.reshape(-1, r.getnchannels())
for s in ("drums", "bass", "other", "vocals"):
    a = rd(f"{sys.argv[1]}/{s}.wav"); b = rd(f"{sys.argv[2]}/{s}.wav"); n = min(len(a), len(b))
    e = a[:n] - b[:n]
    print(f"{s:7s} max abs {abs(e).max():.2e}  SNR {10 * np.log10((b[:n] ** 2).sum() / max((e ** 2).sum(), 1e-30)):6.1f} dB")
PY
out="$w/result-$(hostname -s)-$(date -u +%Y-%m-%dT%H%MZ).md"
{
  echo "# demucs lane Mac job, $(hostname -s), $(date -u)"
  echo "$(sysctl -n machdep.cpu.brand_string); ail-llm $(git -C Ail-LLM rev-parse --short HEAD); demucs-mlx $($py -c 'import importlib.metadata as m; print(m.version("demucs-mlx"))'); song $song ($(afinfo "$w/song.wav" | grep -m1 'Data format' | xargs))"
  for s in song441_20s song441 song; do
    echo "## $s"
    for rep in 1 2; do
      quiet
      t0=$(date +%s)
      Ail-LLM/build/ail-llm demucs "$m" "$s.wav" -o "ail-$s" | grep "demucs:" || true
      echo "ail-llm wall $(( $(date +%s) - t0 )) s"
      for att in default fp32; do
        quiet
        a=""; [ "$att" = fp32 ] && a="--attention fp32"
        rm -rf "mlx-$att-$s"
        t0=$($py -c 'import time; print(time.time())')
        "$dmx" -n htdemucs -b 1 --seed 0 $a -o "mlx-$att-$s" "$s.wav" >/dev/null 2>&1 || echo "demucs-mlx failed"
        echo "demucs-mlx ($att attention) wall $($py -c "import time; print(f'{time.time() - $t0:.2f}')") s"
      done
    done
    for att in default fp32; do
      echo "### $s: ail-llm vs demucs-mlx ($att attention), 16-bit stems"
      $py snr.py "ail-$s" "mlx-$att-$s/$s" || true
    done
    echo "### $s: demucs-mlx default vs fp32 attention"
    $py snr.py "mlx-default-$s/$s" "mlx-fp32-$s/$s" || true
  done
} | tee "$out"
cp "$out" "$here/" 2>/dev/null || true
log "done: $out"
