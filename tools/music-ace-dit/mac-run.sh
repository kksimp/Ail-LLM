#!/usr/bin/env bash
# Lane ace-dit, Mac job: the music DiT in ail-llm (branch claude/project-thread-1t3lp0) against the engine's
# acestep.cpp (Metal and CPU), same inputs (acestep.cpp's --dump), on the M2.
# Run from anywhere: bash /Volumes/ailshare/.../mac-run.sh  (or copy it). Writes results to RES (printed at the end).
# Quiet-Mac rule: waits for no mac-gate and load < 3; models are copied to the internal disk first.
# AIL_REF (optional): a kksimp/ail ref with Q8_0 in quant.gemm_k_pipeline; when set, ail-llm builds with it
# (.ail-version replaced locally, not committed) and each case also runs `ace-dit --gpu`.
set -euo pipefail
ENGINE="${ENGINE:-$HOME/Documents/Projects/music/engine}"
WORK="${WORK:-$HOME/ail-train-work/ace-dit}"
BRANCH="${BRANCH:-claude/project-thread-1t3lp0}"
CASES="${CASES:-t30 t180 s30}"          # t30: turbo 30 s; t180: turbo 3 min; s30: SFT 30 s, 50 steps, CFG 7
STAMP="$(date -u +%Y%m%dT%H%MZ)"
RES="$WORK/results-$STAMP"
mkdir -p "$WORK" "$RES"
log() { echo "[$(date +%T)] $*" | tee -a "$RES/summary.txt"; }

quiet() {
    while pgrep -f mac-gate >/dev/null || [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -ge 3 ]; do
        log "waiting for a quiet Mac (gate running or load >= 3)"; sleep 60
    done
}

# 1. ace-synth from the engine's acestep.cpp build
SYNTH="$(find "$ENGINE/acestep.cpp" -type f -name ace-synth -perm -u+x 2>/dev/null | head -1)"
[ -n "$SYNTH" ] || { log "no ace-synth under $ENGINE/acestep.cpp"; exit 1; }
log "ace-synth: $SYNTH ($(git -C "$ENGINE/acestep.cpp" rev-parse --short HEAD 2>/dev/null || echo '?'))"

# 2. models on the internal disk
MOD="$WORK/models"; mkdir -p "$MOD"
SRC="$ENGINE/models/gguf"
for f in Qwen3-Embedding-0.6B-Q8_0.gguf vae-BF16.gguf acestep-v15-turbo-Q8_0.gguf acestep-v15-sft-Q8_0.gguf; do
    if [ ! -f "$MOD/$f" ]; then
        free_gb=$(df -g "$HOME" | awk 'NR==2{print $4}')
        if [ "$free_gb" -lt 14 ]; then log "only ${free_gb} GB free; not copying $f"; exit 1; fi
        log "copying $f to the internal disk"; cp "$SRC/$f" "$MOD/$f"
    fi
done

# 3. ail-llm at the branch
if [ ! -d "$WORK/Ail-LLM/.git" ]; then git clone -q https://github.com/kksimp/Ail-LLM "$WORK/Ail-LLM"; fi
git -C "$WORK/Ail-LLM" fetch -q origin "$BRANCH"
git -C "$WORK/Ail-LLM" checkout -q --detach FETCH_HEAD
log "ail-llm at $(git -C "$WORK/Ail-LLM" rev-parse --short HEAD)"
if [ -n "${AIL_REF:-}" ]; then
    (cd "$WORK/Ail-LLM" && git ls-remote https://github.com/kksimp/ail "$AIL_REF" | awk '{print $1}' | head -1 > .ail-version.new \
        && if [ -s .ail-version.new ]; then mv .ail-version.new .ail-version; else echo "$AIL_REF" > .ail-version; rm -f .ail-version.new; fi)
    log "ail-llm with AIL $(cat "$WORK/Ail-LLM/.ail-version")"
fi
(cd "$WORK/Ail-LLM" && ./run.sh build) >"$RES/build.log" 2>&1
LLM="$WORK/Ail-LLM/build/ail-llm"

req() { # name synth steps guidance shift duration
cat > "$RES/$1.json" <<J
{"synth_model": "$2", "caption": "Upbeat indie pop with bright electric guitars, punchy drums and a catchy female vocal",
 "lyrics": "[verse]\nWalking down the open road\nSunlight on my face\n[chorus]\nWe are running free tonight\nNothing in our way",
 "bpm": 120, "duration": $6, "keyscale": "G major", "timesignature": "4", "vocal_language": "en",
 "inference_steps": $3, "guidance_scale": $4, "shift": $5, "seed": 42}
J
}

for c in $CASES; do
    case $c in
        t30) req t30 acestep-v15-turbo-Q8_0.gguf 8 1.0 3.0 30 ;;
        t180) req t180 acestep-v15-turbo-Q8_0.gguf 8 1.0 3.0 180 ;;
        s30) req s30 acestep-v15-sft-Q8_0.gguf 50 7.0 1.0 30 ;;
    esac
    model="$(grep -o 'acestep-v15-[a-z]*-Q8_0.gguf' "$RES/$c.json")"
    for run in 1 2; do
        quiet
        rm -rf "$RES/$c-dump"; mkdir -p "$RES/$c-dump"
        "$SYNTH" --models "$MOD" --request "$RES/$c.json" --dump "$RES/$c-dump" --vae-chunk 256 --vae-overlap 32 \
            >"$RES/$c-metal-$run.log" 2>&1 || true
        log "$c acestep.cpp Metal run $run: $(grep -E 'DiT-Generate\] Total' "$RES/$c-metal-$run.log" | tail -1)"
    done
    if [ "$c" = t30 ]; then
        for run in 1 2; do
            quiet
            "$SYNTH" --models "$MOD" --request "$RES/$c.json" --device CPU --vae-chunk 256 --vae-overlap 32 \
                >"$RES/$c-cpu-$run.log" 2>&1 || true
            log "$c acestep.cpp CPU run $run: $(grep -E 'DiT-Generate\] Total|CPU threads' "$RES/$c-cpu-$run.log" | tr '\n' ' ')"
        done
    fi
    for run in 1 2; do
        quiet
        /usr/bin/time -l "$LLM" ace-dit "$MOD/$model" "$RES/$c-dump" "$RES/$c-ours" \
            --steps "$(grep -o '"inference_steps": [0-9]*' "$RES/$c.json" | grep -o '[0-9]*$')" \
            --guidance "$(grep -o '"guidance_scale": [0-9.]*' "$RES/$c.json" | grep -o '[0-9.]*$')" \
            --shift "$(grep -o '"shift": [0-9.]*' "$RES/$c.json" | grep -o '[0-9.]*$')" >"$RES/$c-ours-$run.log" 2>&1 || true
        log "$c ail-llm CPU run $run: $(grep -E 'guidance' "$RES/$c-ours-$run.log" | tail -1) peak $(grep 'maximum resident' "$RES/$c-ours-$run.log" | awk '{print int($1/1048576)}') MB"
    done
    if [ -n "${AIL_REF:-}" ]; then
        for run in 1 2; do
            quiet
            "$LLM" ace-dit "$MOD/$model" "$RES/$c-dump" "$RES/$c-gpu" --gpu \
                --steps "$(grep -o '"inference_steps": [0-9]*' "$RES/$c.json" | grep -o '[0-9]*$')" \
                --guidance "$(grep -o '"guidance_scale": [0-9.]*' "$RES/$c.json" | grep -o '[0-9.]*$')" \
                --shift "$(grep -o '"shift": [0-9.]*' "$RES/$c.json" | grep -o '[0-9.]*$')" >"$RES/$c-gpu-$run.log" 2>&1 || true
            log "$c ail-llm --gpu run $run: $(grep -E 'guidance|failed' "$RES/$c-gpu-$run.log" | tail -2 | tr '\n' ' ')"
        done
    fi
    python3 - "$RES/$c-dump" "$RES/$c-ours" <<'PY' 2>&1 | tee -a "$RES/summary.txt" || true
import sys, struct, math
def load(p):
    b = open(p, 'rb').read(); nd = struct.unpack('<i', b[:4])[0]; n = len(b) // 4 - 1 - nd
    return struct.unpack('<%df' % n, b[4 + 4 * nd:])
a = load(sys.argv[1] + '/dit_x0.bin'); b = load(sys.argv[2] + '/dit_x0.bin')
e = sum((x - y) ** 2 for x, y in zip(a, b)); s = sum(y * y for y in a)
print('  x0 ours vs acestep.cpp Metal: SNR %.1f dB, max abs %.3g' % (10 * math.log10(s / max(e, 1e-30)), max(abs(x - y) for x, y in zip(a, b))))
PY
done
log "done: $RES"
