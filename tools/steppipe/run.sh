#!/usr/bin/env bash
# steppipe Mac A/B: AIL PR 2749 (task.hold, conc.par.29) + Ail-LLM PR 419 (holds the pool), one binary,
# decode at 4 threads with AIL_HOLD=0 (off) against the default (held), interleaved, 1.5B Q4_K_M, --act 8
# and exact. Also t1 once each for scaling. Self-setting-up; reuses ~/ail-scoreboard (models) if there.
#
#   bash run.sh
#
# Knobs: MODEL=PATH (else a qwen2.5-1.5b q4_k_m GGUF on the internal disk), ROUNDS (default 4), N (tokens,
# default 128), THREADS (default 4), QUIET_LOAD=3, QUIET_MAX=10800.
# Writes ~/ail-steppipe/results/hold-<host>-<time>.md and prints it.
set -u
WORK="${WORK:-$HOME/ail-steppipe}"
ROUNDS="${ROUNDS:-4}"; N="${N:-128}"; THREADS="${THREADS:-4}"
QUIET_LOAD="${QUIET_LOAD:-3}"; QUIET_MAX="${QUIET_MAX:-10800}"
AIL_BRANCH=claude/project-thread-7fh07f      # kksimp/ail PR 2749
LLM_BRANCH=claude/project-thread-7fh07f      # kksimp/Ail-LLM PR 419
OS="$(uname -s)"; HOST="$(hostname -s 2>/dev/null || hostname)"; STAMP="$(date -u +%Y-%m-%dT%H%MZ)"
mkdir -p "$WORK/results" "$WORK/logs"
OUT="$WORK/results/hold-$HOST-$STAMP.md"; LOG="$WORK/logs/hold-$STAMP.log"
say() { echo "[steppipe] $*" | tee -a "$LOG" >&2; }

load1() { if [ "$OS" = Darwin ]; then sysctl -n vm.loadavg | awk '{print $2}'; else cut -d' ' -f1 /proc/loadavg; fi; }
wait_quiet() {
  local waited=0 l
  while :; do
    l=$(load1)
    if awk -v l="$l" -v q="$QUIET_LOAD" 'BEGIN{exit !(l < q)}' && ! pgrep -f 'mac-gate\.sh|gate/fanout\.sh|ail selftest|self-host/run' >/dev/null 2>&1; then return 0; fi
    [ "$waited" -ge "$QUIET_MAX" ] && { say "still busy after ${QUIET_MAX}s (load $l)"; return 1; }
    [ $((waited % 300)) -eq 0 ] && say "waiting for a quiet machine (load $l)"
    sleep 30; waited=$((waited + 30))
  done
}

# --- the model (internal disk only) ---
M="${MODEL:-}"
if [ -z "$M" ]; then
  for dir in "$HOME/ail-scoreboard/models" "$HOME/models" "$HOME/ail-train-work/models" "$HOME/ail-train-work"; do
    for f in "$dir"/*.gguf; do
      [ -f "$f" ] || continue
      case "$(basename "$f" | tr 'A-Z' 'a-z')" in *qwen2.5-1.5b*q4_k_m*.gguf|qwen15-q4km.gguf) M="$f"; break 2;; esac
    done
  done
fi
[ -n "$M" ] && [ -f "$M" ] || { say "1.5B Q4_K_M not found on the internal disk: set MODEL=path"; exit 1; }
case "$M" in /Volumes/*) say "model is under /Volumes: copy it to the internal disk first"; exit 1;; esac
say "model $M"

# --- AIL (PR 2749) and Ail-LLM (PR 419) ---
a="$WORK/ail"; d="$WORK/Ail-LLM"
[ -d "$a/.git" ] || git clone -q https://github.com/kksimp/ail.git "$a" || { say "ail clone failed"; exit 1; }
( cd "$a" && git fetch -q origin "$AIL_BRANCH" && git checkout -q --detach FETCH_HEAD ) || { say "no ail branch"; exit 1; }
[ -d "$d/.git" ] || git clone -q https://github.com/kksimp/Ail-LLM.git "$d" || { say "Ail-LLM clone failed"; exit 1; }
( cd "$d" && git fetch -q origin "$LLM_BRANCH" && git checkout -q --detach FETCH_HEAD ) || { say "no Ail-LLM branch"; exit 1; }
ASHA=$(cd "$a" && git rev-parse --short HEAD); LSHA=$(cd "$d" && git rev-parse --short HEAD)
# The Ail-LLM build links the compiler's guide from .ail-src: point it at the same AIL tree.
( cd "$d" && rm -rf .ail-src && ln -s "$a" .ail-src )
say "building AIL $ASHA + Ail-LLM $LSHA"
rm -f "$d/build/ail-llm"
( cd "$a" && ./ail --version ) >"$WORK/logs/ail-build-$ASHA.log" 2>&1 </dev/null
( cd "$d" && AIL="$a/ail" ./run.sh build ) >"$WORK/logs/llm-build-$LSHA.log" 2>&1 </dev/null
[ -x "$d/build/ail-llm" ] || { say "build failed: $WORK/logs/llm-build-$LSHA.log"; exit 1; }
BIN="$d/build/ail-llm"

PROMPT="Write a short story about a lighthouse keeper."
# one run: prints decode tok/s and keeps the token ids
one() { # threads mode-args env...
  local t="$1" mode="$2"; shift 2
  local o; o=$(env "$@" AIL_THREADS="$t" "$BIN" "$M" "$PROMPT" -n "$N" $mode --no-lookup 2>&1)
  echo "$o" | grep '^ids' | md5 -q 2>/dev/null || echo "$o" | grep '^ids' | md5sum | cut -c1-32
  echo "$o" | grep -o 'generated [0-9]* tok in [0-9]* ms ([0-9.]* tok/s)' | grep -o '([0-9.]*' | tr -d '('
}

{
echo "# steppipe hold A/B on $HOST, $STAMP"
echo
echo "AIL $ASHA (PR 2749), Ail-LLM $LSHA (PR 419), model $(basename "$M"), $N tokens, $ROUNDS rounds interleaved, decode tok/s."
echo
} >"$OUT"
for mode in "--act 8" ""; do
  label=${mode:-exact}
  echo "## ${label} at $THREADS threads" >>"$OUT"; echo >>"$OUT"
  echo "| round | off (AIL_HOLD=0) | held | same ids |" >>"$OUT"; echo "|---|---|---|---|" >>"$OUT"
  for r in $(seq "$ROUNDS"); do
    wait_quiet || exit 1
    o=$(one "$THREADS" "$mode" AIL_HOLD=0); h=$(one "$THREADS" "$mode" X=1)
    oi=$(echo "$o" | head -1); ot=$(echo "$o" | tail -1); hi=$(echo "$h" | head -1); ht=$(echo "$h" | tail -1)
    echo "| $r | $ot | $ht | $([ "$oi" = "$hi" ] && echo yes || echo NO) |" >>"$OUT"
    say "$label round $r: off $ot held $ht"
  done
  wait_quiet || exit 1
  t1=$(one 1 "$mode" AIL_HOLD=0 | tail -1)
  echo >>"$OUT"; echo "1 thread (off): $t1" >>"$OUT"; echo >>"$OUT"
done
cat "$OUT"
