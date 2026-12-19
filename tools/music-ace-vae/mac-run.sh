#!/usr/bin/env bash
# Lane ace-vae, Mac job: the music VAE in ail-llm (branch claude/project-thread-njqglz, PR 454) against the
# engine's acestep.cpp neural-codec (Metal, as the engine runs it, and CPU), same inputs, on the M2.
# Cases: 10.24 s (one window) and 180 s (a whole song, the 137 s VAE decode in the engine's logs).
# Run: bash /Volumes/ailshare/.../ace-vae/mac-run.sh (or copy it with mkwav.py beside it). Results in RES.
# Quiet-Mac rule: waits for no mac-gate and load < 3; the VAE file is copied to the internal disk first.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ENGINE="${ENGINE:-$HOME/Documents/Projects/music/engine}"
WORK="${WORK:-$HOME/ail-train-work/ace-vae}"
BRANCH="${BRANCH:-claude/project-thread-njqglz}"
CASES="${CASES:-10 180}"
STAMP="$(date -u +%Y%m%dT%H%MZ)"
RES="$WORK/results-$STAMP"
mkdir -p "$WORK" "$RES"
log() { echo "[$(date +%T)] $*" | tee -a "$RES/summary.txt"; }
quiet() {
    while pgrep -f mac-gate >/dev/null || [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -ge 3 ]; do
        log "waiting for a quiet Mac (gate running or load >= 3)"; sleep 60
    done
}
# A python with numpy (the engine's venvs have it).
PY=python3
for p in python3 "$ENGINE/.venv-llm/bin/python" "$ENGINE/.venv-vc/bin/python" "$ENGINE/.venv-img/bin/python"; do
    if [ -x "$(command -v "$p" 2>/dev/null || echo "$p")" ] && "$p" -c 'import numpy' 2>/dev/null; then PY="$p"; break; fi
done

CODEC="$(find "$ENGINE/acestep.cpp" -type f -name neural-codec -perm -u+x 2>/dev/null | head -1)"
[ -n "$CODEC" ] || { log "no neural-codec under $ENGINE/acestep.cpp"; exit 1; }
log "neural-codec: $CODEC ($(git -C "$ENGINE/acestep.cpp" rev-parse --short HEAD 2>/dev/null || echo '?'))"

MOD="$WORK/models"; mkdir -p "$MOD"
VAE="$MOD/vae-BF16.gguf"
[ -f "$VAE" ] || { log "copying vae-BF16.gguf to the internal disk"; cp "$ENGINE/models/gguf/vae-BF16.gguf" "$VAE"; }

if [ ! -d "$WORK/Ail-LLM/.git" ]; then git clone -q https://github.com/kksimp/Ail-LLM "$WORK/Ail-LLM"; fi
git -C "$WORK/Ail-LLM" fetch -q origin "$BRANCH"
git -C "$WORK/Ail-LLM" checkout -q --detach FETCH_HEAD
log "ail-llm at $(git -C "$WORK/Ail-LLM" rev-parse --short HEAD)"
(cd "$WORK/Ail-LLM" && ./run.sh build) >"$RES/build.log" 2>&1
LLM="$WORK/Ail-LLM/build/ail-llm"

timed() { # label logfile cmd...
    local label="$1" lf="$2"; shift 2
    quiet
    /usr/bin/time -l "$@" >"$lf" 2>&1 || true
    log "$label: $(awk '/real/{print $1" s wall"}' "$lf" | tail -1), peak $(awk '/maximum resident/{print int($1/1048576)" MB"}' "$lf")"
}
snr() { "$PY" - "$@" <<'PY' 2>&1 | tee -a "$RES/summary.txt" || true
import sys, numpy as np, struct
def rd(p):
    b = open(p, 'rb').read()
    if b[:4] == b'RIFF':
        fmt, nch = struct.unpack('<HH', b[20:24]); bits = struct.unpack('<H', b[34:36])[0]
        i = b.find(b'data') + 8
        return np.frombuffer(b[i:], '<f4' if fmt == 3 else '<i2').astype(np.float64)
    return np.frombuffer(b, '<f4').astype(np.float64)
a, r = rd(sys.argv[1]), rd(sys.argv[2]); n = min(len(a), len(r)); d = a[:n] - r[:n]
print('  %s vs %s: SNR %.1f dB, max abs %.3g (%d vs %d numbers)' % (sys.argv[1].split('/')[-1], sys.argv[2].split('/')[-1],
      10 * np.log10((r[:n] ** 2).sum() / max((d ** 2).sum(), 1e-30)), abs(d).max(), len(a), len(r)))
PY
}

for c in $CASES; do
    W="$RES/s$c.wav"
    "$PY" "$HERE/mkwav.py" "$c" "$W"
    for run in 1 2; do
        timed "$c s encode, acestep.cpp Metal run $run" "$RES/enc-ace-$c-$run.log" \
            "$CODEC" --vae "$VAE" --encode -i "$W" -o "$RES/s$c-ace.vae" --vae-chunk 256 --vae-overlap 32
    done
    for run in 1 2; do
        timed "$c s encode, ail-llm CPU run $run" "$RES/enc-ail-$c-$run.log" \
            "$LLM" ace vae encode "$VAE" "$W" "$RES/s$c-ail.vae" --chunk 256 --overlap 32
    done
    snr "$RES/s$c-ail.vae" "$RES/s$c-ace.vae"
    for run in 1 2; do
        timed "$c s decode, acestep.cpp Metal run $run" "$RES/dec-ace-$c-$run.log" \
            "$CODEC" --vae "$VAE" --decode -i "$RES/s$c-ace.vae" -o "$RES/s$c-ace.wav" --format wav32 --vae-chunk 256 --vae-overlap 32
    done
    if [ "$c" = 10 ]; then
        for run in 1 2; do
            timed "$c s decode, acestep.cpp CPU run $run" "$RES/dec-acecpu-$c-$run.log" \
                "$CODEC" --vae "$VAE" --device CPU --decode -i "$RES/s$c-ace.vae" -o "$RES/s$c-acecpu.wav" --format wav32 --vae-chunk 256 --vae-overlap 32
        done
    fi
    for run in 1 2; do
        timed "$c s decode, ail-llm CPU run $run" "$RES/dec-ail-$c-$run.log" \
            "$LLM" ace vae decode "$VAE" "$RES/s$c-ace.vae" "$RES/s$c-ail.wav" --format wav32 --chunk 256 --overlap 32
    done
    snr "$RES/s$c-ail.wav" "$RES/s$c-ace.wav"
    rm -f "$W" "$RES"/*.wav
done
log "done: $RES"
