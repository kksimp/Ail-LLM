#!/usr/bin/env bash
# Lyric assistant (Qwen 3.5 4B MLX) on the Mac, round 2: per-kernel times of DECODE steps (AIL_LLM_Q35_PROF=1 with the
# old loop, AIL_LLM_Q35_PIPE=0), then the one-token product's shape (AIL_LLM_Q35_GEMV_SHAPE=RPS,NSG,UNROLL) swept on
# greedy decode of 256 tokens (pipelined). Quiet-Mac rule; model on the internal disk (MODEL, default the lyric-q35 copy).
set -uo pipefail
WORK="${WORK:-$HOME/ail-train-work/lyric-q35}"
REF="${REF:-claude/project-thread-k7hl42}"
MODEL="${MODEL:-$WORK/model/Qwen3.5-4B-MLX-4bit}"
RES="$WORK/results-b-$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$RES"
log() { echo "[$(date +%T)] $*" | tee -a "$RES/summary.txt"; }
quiet() {
    while pgrep -f mac-gate >/dev/null || [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -ge 3 ]; do sleep 60; done
}
[ -f "$MODEL/config.json" ] || { log "no model at $MODEL"; exit 1; }
D="$WORK/Ail-LLM"
[ -d "$D/.git" ] || git clone -q https://github.com/kksimp/Ail-LLM "$D"
git -C "$D" fetch -q origin "$REF" && git -C "$D" checkout -q --detach FETCH_HEAD
log "ail-llm $REF at $(git -C "$D" rev-parse --short HEAD)"
(cd "$D" && ./run.sh build) >"$RES/build.log" 2>&1 || { log "build failed: $(tail -5 "$RES/build.log")"; exit 1; }
B="$D/build/ail-llm"
P="$(cat "$D/tools/bench/q35-prompt.txt")"
PROMPT="<|im_start|>user
$P<|im_end|>
<|im_start|>assistant
<think>

</think>

"
quiet
AIL_LLM_Q35_PIPE=0 AIL_LLM_Q35_PROF=1 "$B" q35 "$MODEL" "$PROMPT" 40 >"$RES/prof.out" 2>"$RES/prof.log"
log "decode steps, each job alone (us summed over a step's jobs of that kernel / count), last 3 steps:"
grep 'q35 prof: 1 tok' "$RES/prof.log" | tail -3 | sed 's/^/    /' | tee -a "$RES/summary.txt"
for run in 1 2; do
    for sh in 4,2,1 2,4,1 4,4,1 8,2,1 8,1,1 2,2,1 4,2,2 2,4,2 1,8,1 4,1,1; do
        quiet
        AIL_LLM_Q35_GEMV_SHAPE=$sh "$B" q35 "$MODEL" "$PROMPT" 256 >"$RES/shape-$sh-$run.out" 2>"$RES/shape-$sh-$run.log"
        ids="$(grep '^ids' "$RES/shape-$sh-$run.out" | md5 -q 2>/dev/null || grep '^ids' "$RES/shape-$sh-$run.out" | md5sum | cut -c1-32)"
        log "shape $sh run $run: $(grep '^q35:' "$RES/shape-$sh-$run.log" | sed 's/.*tok in [0-9]* ms, //') ids ${ids:0:8} $(grep -E 'Fail|rror' "$RES/shape-$sh-$run.log" | head -1)"
    done
done
log "done: $RES"
