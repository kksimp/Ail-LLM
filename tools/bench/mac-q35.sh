#!/usr/bin/env bash
# Lyric assistant (Qwen 3.5 4B, MLX directory) GPU decode on the Mac: ail-llm `q35` vs mlx-lm on the same prompt
# (./run.sh q35bench), then AIL_LLM_Q35_PROF=1 per-kernel times of decode steps.
# Quiet-Mac rule: waits for no mac-gate and load < 3; model on the internal disk; two runs each.
# REF: Ail-LLM ref to build (default the runner branch: main + AIL_LLM_Q35_TIME + pipelined decode). N: tokens to generate (default 256).
set -uo pipefail
ENGINE="${ENGINE:-$HOME/Documents/Projects/music/engine}"
WORK="${WORK:-$HOME/ail-train-work/lyric-q35}"
REF="${REF:-claude/project-thread-k7hl42}"
N="${N:-256}"
STAMP="$(date -u +%Y%m%dT%H%MZ)"
RES="$WORK/results-$STAMP"
mkdir -p "$WORK" "$RES"
log() { echo "[$(date +%T)] $*" | tee -a "$RES/summary.txt"; }
quiet() {
    while pgrep -f mac-gate >/dev/null || [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -ge 3 ]; do
        sleep 60
    done
}

# The model: a qwen3_5 MLX directory of about 4B (config.json model_type qwen3_5*, safetensors).
MODEL="${MODEL:-}"
if [ -z "$MODEL" ]; then
    for c in $(find "$HOME/.cache/huggingface/hub" "$ENGINE" "$HOME/ail-train-work" -maxdepth 6 -name config.json 2>/dev/null); do
        d="$(dirname "$c")"
        grep -q '"model_type": *"qwen3_5' "$c" 2>/dev/null || continue
        ls "$d"/*.safetensors >/dev/null 2>&1 || continue
        echo "$d $(du -skL "$d" | cut -f1)"
    done > "$RES/candidates.txt"
    log "qwen3_5 MLX directories found:"; sed 's/^/    /' "$RES/candidates.txt" | tee -a "$RES/summary.txt"
    MODEL="$(grep -i 4b "$RES/candidates.txt" | head -1 | cut -d' ' -f1)"
    [ -n "$MODEL" ] || MODEL="$(sort -k2 -n "$RES/candidates.txt" | awk '$2>1500000 && $2<4000000{print $1}' | head -1)"
fi
[ -n "$MODEL" ] || { log "no Qwen 3.5 4B MLX directory found; set MODEL=DIR"; exit 1; }
case "$MODEL" in
    /Volumes/*)
        dst="$WORK/model/$(basename "$MODEL")"
        if [ ! -d "$dst" ]; then
            free_gb=$(df -g "$HOME" | awk 'NR==2{print $4}')
            [ "$free_gb" -ge 14 ] || { log "only ${free_gb} GB free; not copying the model"; exit 1; }
            mkdir -p "$WORK/model"; cp -RL "$MODEL" "$dst"
        fi
        MODEL="$dst";;
esac
log "model: $MODEL ($(du -shL "$MODEL" | cut -f1)), quantization: $(python3 -c "import json,sys;c=json.load(open(sys.argv[1]+'/config.json'));print(c.get('quantization') or c.get('quantization_config'))" "$MODEL")"

# A python with mlx_lm: the engine's own first.
PY="${PY:-}"
if [ -z "$PY" ]; then
    for p in $(find "$ENGINE" "$HOME" -maxdepth 4 -path '*bin/python3' 2>/dev/null) python3; do
        "$p" -c "import mlx_lm" 2>/dev/null && { PY="$p"; break; }
    done
fi
[ -n "$PY" ] || { log "no python with mlx_lm found"; exit 1; }
log "mlx-lm: $PY ($("$PY" -c 'import mlx_lm,mlx.core as mx;print("mlx_lm",mlx_lm.__version__,"mlx",mx.__version__)'))"

D="$WORK/Ail-LLM"
[ -d "$D/.git" ] || git clone -q https://github.com/kksimp/Ail-LLM "$D"
git -C "$D" fetch -q origin "$REF" && git -C "$D" checkout -q --detach FETCH_HEAD
log "ail-llm $REF at $(git -C "$D" rev-parse --short HEAD), AIL $(cut -c1-9 "$D/.ail-version")"
(cd "$D" && ./run.sh build) >"$RES/build.log" 2>&1 || { log "build failed: $(tail -5 "$RES/build.log")"; exit 1; }

# AIL_LLM_Q35_PIPE=1 (default on this branch): each step encoded and committed while the one before runs; 0: the old loop.
for run in 1 2; do
    for pipe in 1 0; do
        quiet
        (cd "$D" && AIL_LLM_Q35_PIPE=$pipe ./run.sh q35bench "$MODEL" "$PY" -n "$N") >"$RES/bench-$run-pipe$pipe.log" 2>&1
        log "q35bench run $run, AIL_LLM_Q35_PIPE=$pipe (-n $N):"; sed 's/^/    /' "$RES/bench-$run-pipe$pipe.log" | grep -v '^    \[' | tail -8 | tee -a "$RES/summary.txt"
    done
done

# Per-kernel times: each job alone in its own command buffer (sums are above a real token's, the split is what counts).
quiet
P="$(cat "$D/tools/bench/q35-prompt.txt")"
PROMPT="<|im_start|>user
$P<|im_end|>
<|im_start|>assistant
<think>

</think>

"
AIL_LLM_Q35_PROF=1 "$D/build/ail-llm" q35 "$MODEL" "$PROMPT" 24 >"$RES/prof.out" 2>"$RES/prof.log"
log "AIL_LLM_Q35_PROF=1, the prompt pass and the last 3 decode steps:"
grep 'q35 prof' "$RES/prof.log" | head -1 | sed 's/^/    /' | tee -a "$RES/summary.txt"
grep 'q35 prof' "$RES/prof.log" | tail -3 | sed 's/^/    /' | tee -a "$RES/summary.txt"
grep '^q35:' "$RES/prof.log" | sed 's/^/    /' | tee -a "$RES/summary.txt"
# Host side of a decode step: building the jobs, run_all (encode + GPU + wait), the token read, the embedding row.
quiet
AIL_LLM_Q35_PIPE=0 AIL_LLM_Q35_TIME=1 "$D/build/ail-llm" q35 "$MODEL" "$PROMPT" 128 >"$RES/time.out" 2>"$RES/time.log"
log "AIL_LLM_Q35_TIME=1, decode steps 9-128 (mean us):"
python3 - "$RES/time.log" <<'PY' | tee -a "$RES/summary.txt"
import re, sys
b=[];r=[];rd=[];e=[]
for l in open(sys.argv[1]):
    m=re.search(r"1 tok at (\d+), (\d+) jobs: build (\d+) us, run_all (\d+) us, read (\d+) us", l)
    if m: b.append(int(m[3])); r.append(int(m[4])); rd.append(int(m[5])); continue
    m=re.search(r"embed (\d+) us", l)
    if m: e.append(int(m[1]))
b,r,rd,e=b[8:],r[8:],rd[8:],e[8:]
f=lambda xs: sum(xs)/max(1,len(xs))
print(f"    {len(b)} steps: build {f(b):.0f}, run_all {f(r):.0f} (min {min(r) if r else 0}), read {f(rd):.0f}, embed {f(e):.0f}; step total {f(b)+f(r)+f(rd)+f(e):.0f} us")
PY
grep '^q35:' "$RES/time.log" | sed 's/^/    /' | tee -a "$RES/summary.txt"
log "done: $RES"
