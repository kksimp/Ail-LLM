#!/usr/bin/env bash
# Lane ace-lm-gpu, Mac job (after mac-lm.sh, reusing its work folder): steps' attention at long positions on Metal.
# Rebuilds $WORK/Ail-LLM-new at the branch head, then for each planner times two-stream steps from positions 0 and
# 1000 (AIL_LLM_ACE_BENCH=200) with attention a key head (default on Metal), a query head with the norms fused
# (AIL_LLM_G3_ATTN=head) and split over 64-position chunks (AIL_LLM_G3_ATTN=split), and checks split against the CPU.
# Quiet-Mac rule as mac-lm.sh. About 10 minutes.
set -uo pipefail
WORK="${WORK:-$HOME/ail-train-work/ace-lm}"
BRANCH="${BRANCH:-claude/project-thread-fubf24}"
RES="$WORK/attn-$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$RES"
log() { echo "[$(date +%T)] $*" | tee -a "$RES/summary.txt"; }
quiet() {
    while pgrep -f mac-gate >/dev/null || [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -ge 3 ]; do
        log "waiting for a quiet Mac"; sleep 60
    done
}
D="$WORK/Ail-LLM-new"
git -C "$D" fetch -q origin "$BRANCH" && git -C "$D" checkout -q --detach FETCH_HEAD
(cd "$D" && ./run.sh build) >"$RES/build.log" 2>&1 || { log "build failed: $(tail -5 "$RES/build.log")"; exit 1; }
log "ail-llm $(git -C "$D" rev-parse --short HEAD)"
B="$D/build/ail-llm"
for sz in 0.6B 4B; do
    f="$(ls "$WORK/models" | grep -E -- "-lm-${sz}-.*\.gguf$" | head -1)"
    [ -n "$f" ] || continue
    REQ="$(ls -t "$WORK"/results-*/"$sz"-d30-new/request.json 2>/dev/null | head -1)"
    [ -n "$REQ" ] || { log "no $sz request from mac-lm.sh"; continue; }
    M="$RES/m-$sz"; mkdir -p "$M"; ln -sf "$WORK/models/$f" "$M/$f"
    for run in 1 2; do
        for at in kv head split; do
            quiet
            AIL_LLM_G3_ATTN=$at AIL_LLM_ACE_BENCH=200 "$B" ace-lm --models "$M" --request "$REQ" --device MTL0 </dev/null >"$RES/$sz-$at-$run.log" 2>&1
            log "$sz attn=$at run $run: $(grep -E 'bench: [0-9]+ steps|Fail|rror' "$RES/$sz-$at-$run.log" | sed 's/.*from position/pos/; s/ ms a step.*/ ms/' | tr '\n' ' ')"
        done
    done
    AIL_LLM_G3_ATTN=split AIL_LLM_ACE_CHECK=100 "$B" ace-lm --models "$M" --request "$REQ" --device MTL0 </dev/null >"$RES/$sz-check-split.log" 2>&1
    log "$sz split check: $(grep -E 'check:|Fail|rror' "$RES/$sz-check-split.log" | tr '\n' ' ')"
done
log "done: $RES"
