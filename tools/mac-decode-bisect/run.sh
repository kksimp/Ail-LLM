#!/usr/bin/env bash
# Mac CPU decode: is the gap to llama.cpp a regression in ail-llm/AIL, or llama.cpp getting faster?
#
#   bash run.sh                  every commit in COMMITS (below), then a profile of the newest
#
# Self-setting-up in $WORK (default ~/ail-decode-bisect): one Ail-LLM clone built at each commit with
# the AIL commit it pins (run.sh build), the scoreboard's llama.cpp (~/ail-scoreboard, built here if
# missing), Qwen2.5 1.5B Instruct Q4_K_M (fetched if missing, deleted at the end if fetched).
# Waits for a quiet Mac (load under 3, no AIL gate) before each binary. Writes
# $WORK/results/decode-bisect-<time>.md and prints it.
#
# Two ways of timing decode, each at 1 and 4 threads, best of REPS (default 3), interleaved:
#   now:  the scoreboard's: --act 8 --no-lookup, the scoreboard's 425-token prompt file, 64 tokens after it
#   dec8: the 2026-12-08 table's: --act 8 --q6 fast, "Hello, my name is", 64 tokens, drafts as each build has them
# llama-bench -n 64 at depth 0 and at the prompt's depth (-d), --repack 0, the same threads.
# Then extra rows for the newest commit: AIL_THREADS unset (ail-llm's own default), and a profile
# (`sample`, 10 s of a 4-thread decode) whose heaviest functions go under the table.
#
# Knobs: COMMITS="sha sha ...", REPS=3, MODEL=path, WORK=dir, LLAMA_BENCH=path, QUIET_LOAD=3.
set -u

WORK="${WORK:-$HOME/ail-decode-bisect}"
REPS="${REPS:-3}"
QUIET_LOAD="${QUIET_LOAD:-3}"
GEN=64
# Oldest first: PR 157 (Dec 8, 49.2-49.7 vs llama.cpp 46.6), PR 159 (physical cores, seed 12.06a),
# seed 12.12a pin, chain 166 pin, chain 169 pin, pin 7c606aa2 (#338), main at the scoreboard (cdca7a3), main now.
COMMITS="${COMMITS:-67d864a c1f44e7 a8fef87 9de34c7 5b591ea 31163ab cdca7a3 origin/main}"
STAMP="$(date -u +%Y-%m-%dT%H%MZ)"
mkdir -p "$WORK/results" "$WORK/bins" "$WORK/logs"
LOG="$WORK/logs/run-$STAMP.log"
OUT="$WORK/results/decode-bisect-$STAMP.md"
say() { echo "[decode-bisect] $*" | tee -a "$LOG" >&2; }

load1() { if [ "$(uname -s)" = Darwin ]; then sysctl -n vm.loadavg | awk '{print $2}'; else cut -d' ' -f1 /proc/loadavg; fi; }
wait_quiet() {
  local waited=0 l
  while :; do
    l=$(load1)
    if awk -v l="$l" -v q="$QUIET_LOAD" 'BEGIN{exit !(l < q)}' \
       && ! pgrep -f 'mac-gate\.sh|gate/fanout\.sh|ail selftest|self-host/run' >/dev/null 2>&1; then return 0; fi
    [ $((waited % 300)) -eq 0 ] && say "waiting for a quiet machine (load $l)"
    sleep 30; waited=$((waited + 30))
    [ "$waited" -ge 10800 ] && { say "still busy after 3 h, timing anyway (marked)"; BUSY=1; return 0; }
  done
}
BUSY=0

# --- Model ---------------------------------------------------------------------------------------
FETCHED=""
if [ -z "${MODEL:-}" ]; then
  for f in "$HOME/ail-scoreboard/models/qwen2.5-1.5b-instruct-q4_k_m.gguf" "$HOME/models/qwen2.5-1.5b-instruct-q4_k_m.gguf" \
           "$HOME/ail-train-work/models/qwen2.5-1.5b-instruct-q4_k_m.gguf" "$WORK/qwen2.5-1.5b-instruct-q4_k_m.gguf"; do
    [ -f "$f" ] && { MODEL="$f"; break; }
  done
fi
if [ -z "${MODEL:-}" ]; then
  MODEL="$WORK/qwen2.5-1.5b-instruct-q4_k_m.gguf"
  say "fetching Qwen2.5 1.5B Instruct Q4_K_M"
  curl -fsSL -o "$MODEL.part" https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf </dev/null \
    && mv "$MODEL.part" "$MODEL" || { say "fetch failed"; exit 1; }
  FETCHED=1
fi
case "$MODEL" in /Volumes/*) say "the model is on /Volumes: copy it to the internal disk first (Kaleb's rule)"; exit 1;; esac
say "model $MODEL"

# --- llama.cpp -----------------------------------------------------------------------------------
if [ -z "${LLAMA_BENCH:-}" ]; then
  for b in "$HOME"/ail-scoreboard/llama.cpp/build-cpu-*/bin/llama-bench; do [ -x "$b" ] && LLAMA_BENCH="$b"; done
fi
if [ -z "${LLAMA_BENCH:-}" ]; then
  command -v cmake >/dev/null || { say "cmake missing (brew install cmake)"; exit 1; }
  d="$WORK/llama.cpp"; b="$d/build-cpu"
  [ -d "$d/.git" ] || git clone -q --filter=blob:none https://github.com/ggml-org/llama.cpp "$d" </dev/null
  ( cd "$d" && git checkout -q --detach 6790357 ) || exit 1
  say "building llama.cpp 6790357 (CPU only)"
  ( cd "$d" && cmake -S . -B "$b" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF -DGGML_BLAS=OFF -DLLAMA_CURL=OFF -DGGML_NATIVE=ON \
      && cmake --build "$b" --target llama-bench -j ) >"$WORK/logs/llama-build.log" 2>&1 </dev/null
  LLAMA_BENCH="$b/bin/llama-bench"
fi
[ -x "$LLAMA_BENCH" ] || { say "no llama-bench"; exit 1; }
say "llama-bench $LLAMA_BENCH"

# --- Builds --------------------------------------------------------------------------------------
D="$WORK/Ail-LLM"
[ -d "$D/.git" ] || git clone -q https://github.com/kksimp/Ail-LLM.git "$D" </dev/null || { say "clone failed"; exit 1; }
( cd "$D" && git fetch -q origin ) </dev/null
BUILT=""
for c in $COMMITS; do
  sha=$(cd "$D" && git rev-parse --short=7 "$c" 2>/dev/null) || { say "no commit $c"; continue; }
  if [ ! -x "$WORK/bins/ail-llm-$sha" ]; then
    say "building $c ($sha)"
    ( cd "$D" && git checkout -q --detach "$sha" && rm -f build/ail-llm && ./run.sh build ) >"$WORK/logs/build-$sha.log" 2>&1 </dev/null
    if [ -x "$D/build/ail-llm" ]; then cp "$D/build/ail-llm" "$WORK/bins/ail-llm-$sha"; else say "build of $sha failed (logs/build-$sha.log)"; continue; fi
  fi
  pin=$(cd "$D" && git show "$sha:.ail-version" 2>/dev/null | cut -c1-9)
  BUILT="$BUILT $sha:$pin"
done
NEWEST=""; for x in $BUILT; do NEWEST="${x%%:*}"; done
[ -n "$NEWEST" ] || { say "nothing built"; exit 1; }

# --- Timing --------------------------------------------------------------------------------------
PROMPT="$WORK/prompt.txt"
if [ -f "$HOME/ail-scoreboard/prompt.txt" ]; then cp "$HOME/ail-scoreboard/prompt.txt" "$PROMPT"
else
  # The scoreboard's prompt, shortened: about 425 tokens of plain prose.
  for i in 1 2 3 4 5 6; do echo "The harbour town woke slowly that autumn. Fishing boats came in before dawn, their decks stacked with crates of mackerel and herring, and the gulls followed them past the breakwater in a loud white cloud. On the quay, the auction house opened its shutters at six, and buyers from the inland markets argued over prices while the ice machines hummed behind them. Part $i."; done >"$PROMPT"
fi

tg_of() { awk '{ if (match($0, /generated [0-9]+ tok in [0-9]+ ms \([0-9.]+/)) { s = substr($0, RSTART, RLENGTH); sub(/.*\(/, "", s); v = s } } END { print (v == "" ? "-" : v) }'; }
pt_of() { awk '{ for (i = 1; i <= NF; i++) if ($i == "prompt" && $(i+2) == "tok") p = $(i+1) } END { print (p == "" ? 425 : p) }'; }

ail_now() { # bin threads(or "") -> "ptok tg"
  local o
  if [ -n "$2" ]; then o=$(AIL_THREADS="$2" "$1" "$MODEL" --prompt-file "$PROMPT" -n $((GEN + 1)) --act 8 --no-lookup 2>&1 </dev/null)
  else o=$(env -u AIL_THREADS "$1" "$MODEL" --prompt-file "$PROMPT" -n $((GEN + 1)) --act 8 --no-lookup 2>&1 </dev/null); fi
  echo "$o" >>"$LOG"
  echo "$(echo "$o" | pt_of) $(echo "$o" | tg_of)"
}
ail_dec8() { # bin threads -> tg
  local o
  o=$(AIL_THREADS="$2" "$1" "$MODEL" "Hello, my name is" -n $GEN --act 8 --q6 fast 2>&1 </dev/null)
  echo "$o" >>"$LOG"
  echo "$o" | tg_of
}
llama_tg() { # threads depth -> tg
  "$LLAMA_BENCH" -m "$MODEL" -t "$1" -p 0 -n $GEN -d "$2" -r 1 --repack 0 -o csv 2>>"$LOG" </dev/null \
    | python3 -c 'import csv,sys; r=list(csv.DictReader(sys.stdin)); print(r[-1]["avg_ts"] if r else "-")' 2>/dev/null || echo "-"
}
best() { awk 'BEGIN{b="-"} {for (i = 1; i <= NF; i++) if ($i != "-" && (b == "-" || $i + 0 > b + 0)) b = $i} END{printf (b == "-" ? "-" : "%.1f"), b}'; }

ROWS=""
LL=""
for x in $BUILT; do
  sha="${x%%:*}"; pin="${x##*:}"; bin="$WORK/bins/ail-llm-$sha"
  wait_quiet
  say "timing $sha (AIL $pin)"
  AIL_THREADS=4 "$bin" "$MODEL" "Hello" -n 1 --act 8 >/dev/null 2>&1 </dev/null   # warm-up
  n1=""; n4=""; d1=""; d4=""; l1a=""; l4a=""; l1b=""; l4b=""; ptok=425
  r=0
  while [ "$r" -lt "$REPS" ]; do
    for t in 1 4; do
      set -- $(ail_now "$bin" "$t"); ptok=$1; nv=$2
      dv=$(ail_dec8 "$bin" "$t")
      if [ "$t" = 1 ]; then n1="$n1 $nv"; d1="$d1 $dv"; else n4="$n4 $nv"; d4="$d4 $dv"; fi
      if [ -z "$LL" ]; then
        # llama.cpp once, interleaved with the first binary's runs.
        a=$(llama_tg "$t" 0); b=$(llama_tg "$t" "$ptok")
        if [ "$t" = 1 ]; then l1a="$l1a $a"; l1b="$l1b $b"; else l4a="$l4a $a"; l4b="$l4b $b"; fi
      fi
    done
    r=$((r + 1))
  done
  if [ -z "$LL" ]; then
    LL="llama.cpp 6790357 (llama-bench -n $GEN --repack 0): t1 $(echo "$l1a" | best) at depth 0, $(echo "$l1b" | best) at depth $ptok; t4 $(echo "$l4a" | best) at depth 0, $(echo "$l4b" | best) at depth $ptok."
  fi
  ROWS="$ROWS| $sha | $pin | $(echo "$n1" | best) | $(echo "$n4" | best) | $(echo "$d1" | best) | $(echo "$d4" | best) |
"
  say "$sha: now t1 $(echo "$n1" | best) t4 $(echo "$n4" | best), dec8 t1 $(echo "$d1" | best) t4 $(echo "$d4" | best)"
done

# The newest build with ail-llm's own thread count.
wait_quiet
bin="$WORK/bins/ail-llm-$NEWEST"
dflt=""
for r in 1 2 3; do set -- $(ail_now "$bin" ""); dflt="$dflt $2"; done
DEF="Newest ($NEWEST) with AIL_THREADS unset (ail-llm's default pool): $(echo "$dflt" | best) tok/s (\`now\` form)."

# Profile: 10 s of a 4-thread decode of the newest build.
PROF="$WORK/results/profile-$NEWEST-$STAMP.txt"
if command -v sample >/dev/null; then
  wait_quiet
  AIL_THREADS=4 "$bin" "$MODEL" --prompt-file "$PROMPT" -n 1500 --act 8 --no-lookup >/dev/null 2>&1 </dev/null &
  pid=$!
  sleep 15
  sample "$pid" 10 -file "$PROF" >/dev/null 2>&1
  kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
  TOP=$(awk '/Sort by top of stack/{f=1; next} f && NF {print} f && /^$/ {exit}' "$PROF" | head -25)
else
  TOP="(no sample command)"
fi

{
  echo "# Mac CPU decode bisect, Qwen2.5 1.5B Q4_K_M, $STAMP"
  echo
  echo "Machine: $(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m). Best of $REPS interleaved runs, tok/s.${BUSY:+ }$( [ "$BUSY" = 1 ] && echo '**Some runs were on a busy machine.**')"
  echo "\`now\`: --act 8 --no-lookup, $GEN tokens after the ~425-token prompt file. \`dec8\`: --act 8 --q6 fast, \"Hello, my name is\", $GEN tokens (the 2026-12-08 form: 49.2-49.7 vs llama.cpp 46.6)."
  echo
  echo "| Ail-LLM | AIL pin | now t1 | now t4 | dec8 t1 | dec8 t4 |"
  echo "|---|---|---|---|---|---|"
  printf "%s" "$ROWS"
  echo
  echo "$LL"
  echo
  echo "$DEF"
  echo
  echo "Profile of the newest at 4 threads (\`sample\`, top of stack; full file $PROF):"
  echo
  echo '```'
  echo "$TOP"
  echo '```'
} >"$OUT"
[ -n "$FETCHED" ] && rm -f "$MODEL"
cat "$OUT"
say "written $OUT"
