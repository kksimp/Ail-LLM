#!/usr/bin/env bash
# Lyric assistant (Qwen 3.5 4B MLX) on the Mac, round 3: q35bench against mlx-lm with the fused one-token products
# (AIL_LLM_Q35_FUSE=1, default) and without (0), two runs each. Quiet-Mac rule; model on the internal disk.
set -uo pipefail
WORK="${WORK:-$HOME/ail-train-work/lyric-q35}"
REF="${REF:-claude/project-thread-k7hl42}"
MODEL="${MODEL:-$WORK/model/Qwen3.5-4B-MLX-4bit}"
PY="${PY:?PY=the engine .venv-llm python}"
N="${N:-256}"
RES="$WORK/results-c-$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$RES"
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
for run in 1 2; do
    for fuse in 1 0; do
        quiet
        (cd "$D" && AIL_LLM_Q35_FUSE=$fuse ./run.sh q35bench "$MODEL" "$PY" -n "$N") >"$RES/bench-$run-fuse$fuse.log" 2>&1
        log "q35bench run $run, AIL_LLM_Q35_FUSE=$fuse (-n $N):"; grep -E 'mlx-lm|ail-llm|greedy|failed|rror' "$RES/bench-$run-fuse$fuse.log" | sed 's/^/    /' | tail -8 | tee -a "$RES/summary.txt"
    done
done
log "done: $RES"
