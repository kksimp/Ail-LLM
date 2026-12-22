#!/usr/bin/env bash
# Lyric assistant (Qwen 3.5 4B MLX) on the Mac, round 4. Two bookings:
#   BUILD_ONLY=1 bash mac-q35d.sh                      builds main (PR 549) and the new kernels, one after the other
#   SKIP_BUILD=1 PY=ENGINE/.venv-llm/bin/python bash mac-q35d.sh    (GPU, quiet) timings; the result is results-d-DATE/summary.txt
# Timings: both builds against mlx-lm twice, each new kernel switched off alone, then kernels left out one kind at a time
# (those tokens are wrong on purpose: the time lost is what the kernel costs). Deletes nothing.
set -uo pipefail
OLD=6710528
NEW=5d39186b79716ee5cfeb48583783d66737e6ef08
WORK="${WORK:-$HOME/ail-train-work/lyric-q35}"; mkdir -p "$WORK"
MODEL="${MODEL:-$WORK/model/Qwen3.5-4B-MLX-4bit}"
RES="$WORK/results-d-$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$RES"
log() { echo "[$(date +%T)] $*" | tee -a "$RES/summary.txt"; }
free_gb() { df -Pk "$WORK" | awk 'NR==2{print int($4/1048576)}'; }
pgrep -x Discord >/dev/null && { log "Discord is open: run this later"; exit 1; }
[ "$(free_gb)" -ge 11 ] || { log "only $(free_gb) GB free"; exit 1; }
if [ -z "${SKIP_BUILD:-}" ]; then
    for v in old new; do
        [ $v = old ] && c=$OLD || c=$NEW
        D="$WORK/q35-$v"
        [ -d "$D/.git" ] || git clone -q https://github.com/kksimp/Ail-LLM "$D" || { log "clone failed"; exit 1; }
        git -C "$D" fetch -q origin main claude/project-thread-k7hl42 && git -C "$D" checkout -q --detach "$c" || { log "checkout $c failed"; exit 1; }
        [ $v = new ] && [ ! -d "$D/.ail-src" ] && [ -d "$WORK/q35-old/.ail-src" ] && cp -R "$WORK/q35-old/.ail-src" "$D/.ail-src"
        s=$SECONDS
        rm -f "$D/build/ail-llm"
        (cd "$D" && ./run.sh build) >"$RES/build-$v.log" 2>&1 && [ -x "$D/build/ail-llm" ] || { grep -A6 '^error' "$RES/build-$v.log" | head -40 | tee -a "$RES/summary.txt"; log "build $v failed"; exit 1; }
        log "built $v $(git -C "$D" rev-parse --short HEAD) in $((SECONDS - s)) s"
    done
fi
[ -n "${BUILD_ONLY:-}" ] && exit 0
PY="${PY:?PY=the engine .venv-llm python}"
[ -f "$MODEL/config.json" ] || { log "no model at $MODEL"; exit 1; }
O="$WORK/q35-old/build/ail-llm"; B="$WORK/q35-new/build/ail-llm"; D="$WORK/q35-new"
log "old $(git -C "$WORK/q35-old" rev-parse --short HEAD), new $(git -C "$D" rev-parse --short HEAD), mlx-lm $("$PY" -c 'import importlib.metadata as m; print(m.version("mlx-lm"), "mlx", m.version("mlx"))'), load $(sysctl -n vm.loadavg)"
PROMPT="<|im_start|>user
$(cat "$D/tools/bench/q35-prompt.txt")<|im_end|>
<|im_start|>assistant
<think>

</think>

"
for run in 1 2; do for v in old new; do
    python3 "$D/tools/bench/q35bench.py" "$WORK/q35-$v/build/ail-llm" "$MODEL" "$PY" -n 256 >"$RES/bench-$v-$run.log" 2>&1
    log "$v against mlx-lm, run $run:"; sed 's/^/    /' "$RES/bench-$v-$run.log" | tail -6 | tee -a "$RES/summary.txt"
done; done
one() { # label binary [VAR=value ...]
    local l="$1" b="$2"; shift 2
    env "$@" "$b" q35 "$MODEL" "$PROMPT" 192 >"$RES/$l.out" 2>"$RES/$l.log"
    log "$l: $(grep '^q35:' "$RES/$l.log" | sed 's/^q35: //') ids $(grep '^ids' "$RES/$l.out" | md5 | cut -c1-8) $(grep -iE 'fail|error' "$RES/$l.log" | head -2 | tr '\n' ' ')"
}
for run in 1 2; do
    one "old-$run" "$O" X=1
    one "new-$run" "$B" X=1
    one "new-all-off-$run" "$B" AIL_LLM_Q35_SUMS=tree AIL_LLM_Q35_GDN_ROWS=1 AIL_LLM_Q35_GLU=0
    one "tree-sums-$run" "$B" AIL_LLM_Q35_SUMS=tree
    one "no-glu-$run" "$B" AIL_LLM_Q35_GLU=0
    for r in 1 2 8; do one "gdn-rows-$r-$run" "$B" AIL_LLM_Q35_GDN_ROWS=$r; done
done
log "kernels left out (compare with new):"
for k in rms q35_conv q35_gdn q35_gnorm q35_attn_prep q35_attn "gate up glu" "prod down" "gdn qkvz" "gdn out" "attn qkv" "attn o" head q35_argmax; do
    one "skip-${k// /-}" "$B" "AIL_LLM_Q35_SKIP=$k"
done
one "skip-small" "$B" "AIL_LLM_Q35_SKIP=rms,q35_conv,q35_gdn,q35_gnorm,q35_attn_prep,q35_attn"
log "load $(sysctl -n vm.loadavg); done: $RES"
