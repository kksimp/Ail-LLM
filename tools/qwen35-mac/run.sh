#!/usr/bin/env bash
# Qwen3.5 0.8B prompt on this Mac: Ail-LLM main against the rec-cpu chain, at 1 and 4 threads,
# a same-bits check, and one profile of each (macOS `sample`).
#
#   bash run.sh
#
# It sets itself up in $WORK (default ~/ail-train-work/rec-cpu-qwen35):
#   - Ail-LLM origin/main, built with the AIL commit main pins (run.sh build);
#   - Ail-LLM claude/rec-cpu-macchain (main + PRs 405, 408, 414), built with
#     AIL claude/rec-cpu-macchain (pin 7c606aa25 + PRs 2716, 2737, 2739, 2745);
#   - the model: Qwen3.5-0.8B-Q8_0.gguf found in the usual folders, else downloaded from
#     Hugging Face (ggml-org/Qwen3.5-0.8B-GGUF) into $WORK and deleted at the end;
#   - waits for load under 3 and no AIL gate before each timed block.
# Writes $WORK/results/qwen35-mac-<stamp>.md (also printed at the end) and the profiles beside it.
#
# Knobs: REPS=3 (runs each, interleaved), THREADS=4, MODEL=path, LLAMA_BENCH=path (optional
# reference column; found in ~/ail-scoreboard by default), KEEP_MODEL=1.
set -u
WORK="${WORK:-$HOME/ail-train-work/rec-cpu-qwen35}"
REPS="${REPS:-3}"
THREADS="${THREADS:-4}"
ARGS="--act 8 --no-lookup"
STAMP="$(date -u +%Y-%m-%dT%H%MZ)"
mkdir -p "$WORK/results" "$WORK/logs" "$WORK/models"
LOG="$WORK/logs/run-$STAMP.log"
OUT="$WORK/results/qwen35-mac-$STAMP.md"
PROF="$WORK/results/prof-$STAMP"
mkdir -p "$PROF"
say() { echo "[qwen35-mac] $*" | tee -a "$LOG" >&2; }

load1() { sysctl -n vm.loadavg 2>/dev/null | awk '{print $2}' || cut -d' ' -f1 /proc/loadavg; }
wait_quiet() {
  local waited=0 l
  while :; do
    l=$(load1)
    if awk -v l="$l" 'BEGIN{exit !(l < 3)}' && ! pgrep -f 'mac-gate\.sh|gate/fanout\.sh|ail selftest|self-host/run' >/dev/null 2>&1; then
      return 0
    fi
    [ $((waited % 300)) -eq 0 ] && say "waiting for a quiet machine (load $l)"
    [ "$waited" -ge 10800 ] && { say "still busy after 3 h, stopping"; exit 1; }
    sleep 30; waited=$((waited + 30))
  done
}

# --- Builds ---------------------------------------------------------------------------------------
clone_at() { # url dir ref
  [ -d "$2/.git" ] || git clone -q "$1" "$2" || { say "clone of $1 failed"; exit 1; }
  ( cd "$2" && git fetch -q origin && git checkout -q --detach "$3" ) || { say "no $3 in $2"; exit 1; }
}

say "work dir $WORK, log $LOG"
clone_at https://github.com/kksimp/Ail-LLM.git "$WORK/llm-main" origin/main
clone_at https://github.com/kksimp/Ail-LLM.git "$WORK/llm-chain" origin/claude/rec-cpu-macchain
clone_at https://github.com/kksimp/ail.git "$WORK/ail-chain" origin/claude/rec-cpu-macchain
MAIN_SHA=$(git -C "$WORK/llm-main" rev-parse --short HEAD)
CHAIN_SHA=$(git -C "$WORK/llm-chain" rev-parse --short HEAD)
AIL_CHAIN_SHA=$(git -C "$WORK/ail-chain" rev-parse --short=9 HEAD)
MAIN_PIN=$(cut -c1-9 "$WORK/llm-main/.ail-version")

say "building Ail-LLM main $MAIN_SHA (AIL $MAIN_PIN)"
rm -f "$WORK/llm-main/build/ail-llm"
( cd "$WORK/llm-main" && ./run.sh build ) >"$WORK/logs/build-main.log" 2>&1 </dev/null
[ -x "$WORK/llm-main/build/ail-llm" ] || { say "main build failed: $WORK/logs/build-main.log"; exit 1; }
say "building the AIL chain $AIL_CHAIN_SHA and Ail-LLM chain $CHAIN_SHA (first ./ail use builds the compiler)"
rm -f "$WORK/llm-chain/build/ail-llm"
( cd "$WORK/llm-chain" && AIL="$WORK/ail-chain/ail" ./run.sh build ) >"$WORK/logs/build-chain.log" 2>&1 </dev/null
[ -x "$WORK/llm-chain/build/ail-llm" ] || { say "chain build failed: $WORK/logs/build-chain.log"; exit 1; }
MAINB="$WORK/llm-main/build/ail-llm"
CHAINB="$WORK/llm-chain/build/ail-llm"

# --- Model ----------------------------------------------------------------------------------------
FETCHED=""
M="${MODEL:-}"
if [ -z "$M" ]; then
  for d in "$WORK/models" "$HOME/ail-scoreboard/models" "$HOME/models" "$HOME/ail-train-work/models" "$HOME/ail-train-work"; do
    for f in "$d"/*.gguf; do
      [ -f "$f" ] || continue
      case "$(basename "$f" | tr 'A-Z' 'a-z')" in qwen3.5-0.8b*q8_0*.gguf) M="$f"; break 2;; esac
    done
  done
fi
if [ -z "$M" ]; then
  M="$WORK/models/Qwen3.5-0.8B-Q8_0.gguf"
  say "downloading the model"
  curl -fsSL -o "$M.part" "https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q8_0.gguf" </dev/null \
    && mv "$M.part" "$M" || { say "download failed"; exit 1; }
  FETCHED=1
fi
case "$M" in /Volumes/*) say "model is on /Volumes: copy it to the internal disk (or set MODEL)"; exit 1;; esac
say "model $M"

# The scoreboard's prompt (428 tokens on this model), and three copies of it for the profiles.
PROMPT="$WORK/prompt.txt"
cat >"$PROMPT" <<'EOF'
The harbour town woke slowly that autumn. Fishing boats came in before dawn, their decks stacked with crates of mackerel and herring, and the gulls followed them past the breakwater in a loud white cloud. On the quay, the auction house opened its shutters at six, and buyers from the inland markets argued over prices while the ice machines hummed behind them. By eight the cafes were full of people reading the morning papers, which that week were mostly about the new railway line, the price of diesel and a dispute between the council and the ferry company over the timetable for the winter months.
Further up the hill, the old school had been turned into a library and a small museum. Its collection was modest: a few ship models, a wall of photographs from the great storm of the last century, the logbooks of the lifeboat station and a cabinet of instruments that nobody could quite identify. Volunteers ran it on weekdays, and the most popular exhibit was a map of the coast drawn by a lighthouse keeper who had spent forty years measuring the tides and recording every wreck he saw.
In the evenings the town changed again. Lights came on along the promenade, the fish restaurants set out their tables, and a brass band practised in the hall behind the church. Visitors walked out to the end of the pier to watch the sun go down over the islands, and the locals complained, as they always did, that the summer people had stayed too long. Yet everyone agreed that the season had been a good one, better than the year before, and that the town would need every bit of that money once the gales arrived and the roads to the north were closed by snow.
The council met on Thursday to discuss the harbour wall. Engineers had found cracks in the older section, and repairs would take most of the winter. Some members wanted to raise the harbour dues to pay for it; others argued that the boats could not afford another increase after a difficult year. The meeting ran late, and in the end they agreed only to ask for more estimates and to meet again in a month.
EOF
LONG="$WORK/prompt3.txt"
cat "$PROMPT" "$PROMPT" "$PROMPT" >"$LONG"

# --- Same bits on ARM64 ---------------------------------------------------------------------------
SAME=""
for mode in "" "--act 8"; do
  a=$("$CHAINB" "$M" --prompt-file "$PROMPT" -n 24 --quiet $mode --logits "$WORK/a.bin" 2>&1 </dev/null | grep '^ids')
  b=$("$MAINB" "$M" --prompt-file "$PROMPT" -n 24 --quiet $mode --logits "$WORK/b.bin" 2>&1 </dev/null | grep '^ids')
  if [ -n "$a" ] && [ "$a" = "$b" ] && cmp -s "$WORK/a.bin" "$WORK/b.bin"; then r=same; else r=DIFFERENT; fi
  SAME="$SAME ${mode:-exact}: $r;"
  say "logits and ids ${mode:-exact}: $r"
done

# --- Timing ---------------------------------------------------------------------------------------
pp() { # bin threads -> prompt tok/s
  AIL_HUGE_PAGES=1 AIL_THREADS="$2" "$1" "$M" --prompt-file "$PROMPT" -n 1 --quiet $ARGS 2>&1 </dev/null \
    | tee -a "$LOG" | sed -n 's/.*prompt [0-9]* tok in [0-9]* ms (\([0-9.]*\) tok\/s.*/\1/p' | head -1
}
LB="${LLAMA_BENCH:-}"
if [ -z "$LB" ]; then LB=$(ls "$HOME"/ail-scoreboard/llama.cpp/build-cpu-*/bin/llama-bench 2>/dev/null | head -1); fi
lpp() { # threads
  [ -n "$LB" ] && [ -x "$LB" ] || { echo "-"; return; }
  "$LB" -m "$M" -t "$1" -r 1 -o csv --repack 0 -p 428 -n 0 2>>"$LOG" </dev/null | python3 -c '
import csv, sys
r = list(csv.DictReader(sys.stdin)); print(r[-1]["avg_ts"] if r else "-")' 2>/dev/null || echo "-"
}
stats() { tr ' ' '\n' | grep -v '^$' | sort -n | awk '{a[NR]=$1} END{if (NR == 0) {print "- / -"; exit} printf "%.1f / %.1f\n", a[NR], a[int((NR+1)/2)]}'; }

"$CHAINB" "$M" "Hello" -n 1 --quiet $ARGS >/dev/null 2>&1 </dev/null   # warm the page cache
ROWS=""
for t in 1 "$THREADS"; do
  wait_quiet
  m=""; c=""; l=""
  for r in $(seq "$REPS"); do
    m="$m $(pp "$MAINB" "$t")"; c="$c $(pp "$CHAINB" "$t")"; l="$l $(lpp "$t")"
    say "t$t run $r: main$m | chain$c | llama$l"
  done
  ROWS="$ROWS| t$t | $(echo "$m" | stats) | $(echo "$c" | stats) | $(echo "$l" | stats) |
"
done

# --- Profiles (macOS sample, 3x prompt so the run outlasts the sampling) --------------------------
profile() { # name bin threads
  local f="$PROF/$1.txt" pid
  wait_quiet
  AIL_HUGE_PAGES=1 AIL_THREADS="$3" "$2" "$M" --prompt-file "$LONG" -n 1 --quiet $ARGS >>"$LOG" 2>&1 </dev/null &
  pid=$!
  sleep 2
  sample "$pid" 8 1 -mayDie -file "$f" >/dev/null 2>&1
  wait "$pid"
  # The leaf functions, heaviest first.
  awk '/Sort by top of stack/ {on = 1; next} on && NF >= 2 {print}' "$f" | head -40 >"$PROF/$1-top.txt"
}
if command -v sample >/dev/null; then
  profile main-t1 "$MAINB" 1
  profile chain-t1 "$CHAINB" 1
  profile chain-t$THREADS "$CHAINB" "$THREADS"
fi

# --- Result ---------------------------------------------------------------------------------------
{
  echo "# Qwen3.5 0.8B Q8_0 prompt on $(hostname -s), $STAMP"
  echo
  echo "Ail-LLM main $MAIN_SHA (AIL $MAIN_PIN) against the chain $CHAIN_SHA (AIL $AIL_CHAIN_SHA). \`$ARGS\`, AIL_HUGE_PAGES=1, 428-token prompt, $REPS interleaved runs, best / median tok/s. llama-bench \`--repack 0\`: ${LB:-not found}."
  echo
  echo "Same output on $(uname -m) (chain vs main, ids + logits):$SAME"
  echo
  echo "| threads | main | chain | llama.cpp |"
  echo "|---|---|---|---|"
  printf "%s" "$ROWS"
  for p in "$PROF"/*-top.txt; do
    [ -f "$p" ] || continue
    echo
    echo "## Profile $(basename "$p" -top.txt) (sample, top of stack)"
    echo
    echo '```'
    cat "$p"
    echo '```'
  done
} >"$OUT"
[ -n "$FETCHED" ] && [ "${KEEP_MODEL:-0}" != 1 ] && rm -f "$M"
cat "$OUT"
say "written $OUT (full profiles in $PROF)"
