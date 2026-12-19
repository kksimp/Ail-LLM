#!/usr/bin/env bash
# Lane ace-front, Mac job: `ail-llm ace-synth` (the engine's renderer in AIL) against the engine's
# acestep.cpp ace-synth (Metal, as the engine runs it), whole songs from the same request JSON:
# a 30 s and a 3 min turbo song, same seed. Prints wall time, stage times, peak memory and the
# audio SNR of ours against acestep.cpp's WAV.
# Quiet-Mac rule: waits for no mac-gate and load < 3; models are copied to the internal disk first;
# two runs each.
# BRANCH: the Ail-LLM branch (default the ace-synth PR's). AIL_REF (optional): a kksimp/ail ref with
# Q8_0 in quant.gemm_k_pipeline; when set, ail-llm builds with it and also runs `--device MTL0`
# (the DiT's products on the GPU).
set -euo pipefail
ENGINE="${ENGINE:-$HOME/Documents/Projects/music/engine}"
WORK="${WORK:-$HOME/ail-train-work/ace-synth}"
BRANCH="${BRANCH:-claude/project-thread-ocfdba}"
CASES="${CASES:-t30 t180}"
STAMP="$(date -u +%Y%m%dT%H%MZ)"
RES="$WORK/results-$STAMP"
mkdir -p "$WORK" "$RES"
log() { echo "[$(date +%T)] $*" | tee -a "$RES/summary.txt"; }

quiet() {
    while pgrep -f mac-gate >/dev/null || [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -ge 3 ]; do
        log "waiting for a quiet Mac (gate running or load >= 3)"; sleep 60
    done
}

# 1. The engine's ace-synth.
SYNTH="$(find "$ENGINE/acestep.cpp" -type f -name ace-synth -perm -u+x 2>/dev/null | head -1)"
[ -n "$SYNTH" ] || SYNTH="$(find "$ENGINE" -maxdepth 3 -type f -name ace-synth -perm -u+x 2>/dev/null | head -1)"
[ -n "$SYNTH" ] || { log "no ace-synth under $ENGINE"; exit 1; }
log "ace-synth: $SYNTH"

# 2. Models on the internal disk (the DiT, text encoder and VAE only: ace-synth picks the first VAE
# and text encoder it finds, so the folder holds just these).
MOD="$WORK/models"; mkdir -p "$MOD"
SRC="$ENGINE/models/gguf"
for f in Qwen3-Embedding-0.6B-Q8_0.gguf vae-BF16.gguf acestep-v15-turbo-Q8_0.gguf; do
    if [ ! -f "$MOD/$f" ]; then
        if [ -f "$HOME/ail-train-work/ace-dit/models/$f" ]; then
            cp "$HOME/ail-train-work/ace-dit/models/$f" "$MOD/$f"; continue
        fi
        free_gb=$(df -g "$HOME" | awk 'NR==2{print $4}')
        if [ "$free_gb" -lt 14 ]; then log "only ${free_gb} GB free; not copying $f"; exit 1; fi
        log "copying $f to the internal disk"; cp "$SRC/$f" "$MOD/$f"
    fi
done

# 3. ail-llm at the branch.
if [ ! -d "$WORK/Ail-LLM/.git" ]; then git clone -q https://github.com/kksimp/Ail-LLM "$WORK/Ail-LLM"; fi
git -C "$WORK/Ail-LLM" fetch -q origin "$BRANCH"
git -C "$WORK/Ail-LLM" checkout -q --detach FETCH_HEAD
log "ail-llm at $(git -C "$WORK/Ail-LLM" rev-parse --short HEAD)"
if [ -n "${AIL_REF:-}" ]; then
    (cd "$WORK/Ail-LLM" && git ls-remote https://github.com/kksimp/ail "$AIL_REF" | awk '{print $1}' | head -1 > .ail-version.new \
        && if [ -s .ail-version.new ]; then mv .ail-version.new .ail-version; else echo "$AIL_REF" > .ail-version; rm -f .ail-version.new; fi)
    log "ail-llm with AIL $(cat "$WORK/Ail-LLM/.ail-version")"
fi
(cd "$WORK/Ail-LLM" && ./run.sh build) >"$RES/build.log" 2>&1 || { log "build failed: $(tail -5 "$RES/build.log")"; exit 1; }
LLM="$WORK/Ail-LLM/build/ail-llm"

# 4. Requests: the song plan of an earlier render (its audio codes) when the engine has one, so the
# DiT gets the planner's context as in a real render; else text only.
PLAN="$(ls -t "$ENGINE"/outputs/*.plan.json "$ENGINE"/../outputs/*.plan.json 2>/dev/null | head -1 || true)"
log "plan: ${PLAN:-none (text-only requests)}"
python3 - "$RES" "${PLAN:-}" <<'PY'
import json, sys
res, plan = sys.argv[1], sys.argv[2]
p = json.load(open(plan)) if plan else {}
codes = [c for c in p.get("audio_codes", "").split(",") if c.strip()]
base = {"synth_model": "acestep-v15-turbo-Q8_0.gguf",
        "caption": p.get("caption") or "Upbeat indie pop with bright electric guitars, punchy drums and a catchy female vocal",
        "lyrics": p.get("lyrics") or "[verse]\nWalking down the open road\nSunlight on my face\n[chorus]\nWe are running free tonight\nNothing in our way",
        "bpm": p.get("bpm") or 120, "keyscale": p.get("keyscale") or "G major", "timesignature": p.get("timesignature") or "4",
        "vocal_language": p.get("vocal_language") or "en",
        "inference_steps": 8, "guidance_scale": 1.0, "shift": 3.0, "seed": 42, "output_format": "wav16"}
for name, secs in (("t30", 30), ("t180", 180)):
    r = dict(base, duration=secs)
    if codes:
        r["audio_codes"] = ",".join(codes[:secs * 5])
        r["duration"] = min(secs, len(codes) / 5)
    for who in ("ace", "ours", "gpu"):
        import os
        os.makedirs(f"{res}/{name}-{who}", exist_ok=True)
        json.dump(r, open(f"{res}/{name}-{who}/request.json", "w"), indent=1)
    print(name, "duration", r["duration"], "codes", len(r.get("audio_codes", "").split(",")) if codes else 0)
PY

snr() { # a.wav b.wav
python3 - "$1" "$2" <<'PY'
import sys, wave, array, math
def rd(p):
    w = wave.open(p); a = array.array('h'); a.frombytes(w.readframes(w.getnframes())); return a
a, b = rd(sys.argv[1]), rd(sys.argv[2]); n = min(len(a), len(b))
e = sum((a[i] - b[i]) ** 2 for i in range(n)); s = sum(b[i] ** 2 for i in range(n))
print("audio SNR %.1f dB over %d samples" % (10 * math.log10(s / max(e, 1)), n))
PY
}

for c in $CASES; do
    for run in 1 2; do
        quiet
        rm -f "$RES/$c-ace/request0.wav"
        /usr/bin/time -l "$SYNTH" --models "$MOD" --request "$RES/$c-ace/request.json" --vae-chunk 256 --vae-overlap 32 \
            >"$RES/$c-ace-$run.log" 2>&1 || true
        log "$c acestep.cpp Metal run $run: $(grep -E 'real' "$RES/$c-ace-$run.log" | awk '{print $1 " s"}') peak $(grep 'maximum resident' "$RES/$c-ace-$run.log" | awk '{print int($1/1048576)}') MB; $(grep -E 'DiT-Generate\] Total|VAE-Decode Batch0\] Decode' "$RES/$c-ace-$run.log" | tr '\n' ' ')"
    done
    for run in 1 2; do
        quiet
        /usr/bin/time -l "$LLM" ace-synth --models "$MOD" --request "$RES/$c-ours/request.json" --vae-chunk 256 --vae-overlap 32 \
            >"$RES/$c-ours-$run.log" 2>&1 || true
        log "$c ail-llm CPU run $run: $(grep -E 'real' "$RES/$c-ours-$run.log" | awk '{print $1 " s"}') peak $(grep 'maximum resident' "$RES/$c-ours-$run.log" | awk '{print int($1/1048576)}') MB; $(grep -E 'DiT-Generate\] Total|VAE-Decode Batch0\] Decode|Encode-TextEnc|Fail|FATAL' "$RES/$c-ours-$run.log" | tr '\n' ' ')"
    done
    [ -f "$RES/$c-ours/request0.wav" ] && [ -f "$RES/$c-ace/request0.wav" ] && log "$c ail-llm CPU vs acestep.cpp Metal: $(snr "$RES/$c-ours/request0.wav" "$RES/$c-ace/request0.wav")"
    if [ -n "${AIL_REF:-}" ]; then
        for run in 1 2; do
            quiet
            /usr/bin/time -l "$LLM" ace-synth --models "$MOD" --request "$RES/$c-gpu/request.json" --vae-chunk 256 --vae-overlap 32 --device MTL0 \
                >"$RES/$c-gpu-$run.log" 2>&1 || true
            log "$c ail-llm MTL0 run $run: $(grep -E 'real' "$RES/$c-gpu-$run.log" | awk '{print $1 " s"}') peak $(grep 'maximum resident' "$RES/$c-gpu-$run.log" | awk '{print int($1/1048576)}') MB; $(grep -E 'DiT-Generate\] Total|VAE-Decode Batch0\] Decode|Fail|FATAL' "$RES/$c-gpu-$run.log" | tr '\n' ' ')"
        done
        [ -f "$RES/$c-gpu/request0.wav" ] && log "$c ail-llm MTL0 vs acestep.cpp Metal: $(snr "$RES/$c-gpu/request0.wav" "$RES/$c-ace/request0.wav")"
    fi
done
log "done: $RES"
cat "$RES/summary.txt"
