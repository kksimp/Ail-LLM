#!/usr/bin/env bash
# M2 decode ceiling probe (lane a64-decode). Is CPU decode on the Mac bound by memory or by compute/regions?
#
#   bash run.sh
#
# Self-setting-up in $WORK (default ~/ail-a64-decode). Per model (Qwen2.5 1.5B Q4_K_M, Llama 3.2 1B Q4_K_M,
# found locally or fetched, fetched ones deleted at the end; never from /Volumes):
#   1. tools/ceiling/decode_read.c (Ail-LLM branch claude/project-thread-l9bzlr): reads every byte a decode
#      token reads, at 1/2/3/4/6/8 threads, as one region a token (the wall) and in decode's row split with
#      a spinning and a parking barrier between product groups. No compute.
#   2. ail-llm (Ail-LLM origin/main, AIL it pins) and llama-bench (scoreboard build, --repack 0) decode at
#      1 and 4 threads, the scoreboard form (--act 8 --no-lookup, 425-token prompt file, 64 tokens), best
#      of REPS (2) interleaved.
#   3. `sample` profiles (6 s, top of stack) of a 4-thread decode of each program.
# Waits for a quiet Mac (load under 3, no AIL gate) before each model. Writes
# $WORK/results/a64-decode-<time>.md, prints it, and copies it to $COPY_TO if that folder exists.
# Knobs: REPS=2, WORK=dir, LLAMA_BENCH=path, AIL_LLM=path (a built ail-llm), QUIET_LOAD=3.
set -u
WORK="${WORK:-$HOME/ail-a64-decode}"
REPS="${REPS:-2}"
QUIET_LOAD="${QUIET_LOAD:-3}"
COPY_TO="${COPY_TO:-/Volumes/ailshare/a64-decode}"
GEN=64
STAMP="$(date -u +%Y-%m-%dT%H%MZ)"
mkdir -p "$WORK/results" "$WORK/logs" "$WORK/models"
LOG="$WORK/logs/run-$STAMP.log"
OUT="$WORK/results/a64-decode-$STAMP.md"
say() { echo "[a64-decode] $*" | tee -a "$LOG" >&2; }

load1() { if [ "$(uname -s)" = Darwin ]; then sysctl -n vm.loadavg | awk '{print $2}'; else cut -d' ' -f1 /proc/loadavg; fi; }
BUSY=0
wait_quiet() {
  local waited=0 l
  while :; do
    l=$(load1)
    if awk -v l="$l" -v q="$QUIET_LOAD" 'BEGIN{exit !(l < q)}' \
       && ! pgrep -f 'mac-gate\.sh|gate/fanout\.sh|ail selftest|self-host/run|ail-decode-bisect|ail-scoreboard/run' >/dev/null 2>&1; then return 0; fi
    [ $((waited % 300)) -eq 0 ] && say "waiting for a quiet machine (load $l)"
    sleep 30; waited=$((waited + 30))
    [ "$waited" -ge 10800 ] && { say "still busy after 3 h, timing anyway (marked)"; BUSY=1; return 0; }
  done
}

# --- Ail-LLM: the probe source and a built binary -----------------------------------------------------
D="$WORK/Ail-LLM"
[ -d "$D/.git" ] || git clone -q https://github.com/kksimp/Ail-LLM.git "$D" </dev/null || { say "clone failed"; exit 1; }
( cd "$D" && git fetch -q origin main claude/project-thread-l9bzlr ) </dev/null
MAIN=$(cd "$D" && git rev-parse --short=7 origin/main)
( cd "$D" && git show origin/claude/project-thread-l9bzlr:tools/ceiling/decode_read.c ) >"$WORK/decode_read.c" 2>>"$LOG" \
  || { say "no probe source on the branch"; exit 1; }
cc -O3 -mcpu=native -pthread "$WORK/decode_read.c" -o "$WORK/decode_read" 2>>"$LOG" \
  || cc -O3 -pthread "$WORK/decode_read.c" -o "$WORK/decode_read" 2>>"$LOG" || { say "probe build failed"; exit 1; }
if [ -z "${AIL_LLM:-}" ]; then
  for b in "$HOME/ail-decode-bisect/bins/ail-llm-$MAIN" "$WORK/bins/ail-llm-$MAIN"; do [ -x "$b" ] && AIL_LLM="$b"; done
fi
if [ -z "${AIL_LLM:-}" ]; then
  say "building Ail-LLM $MAIN"
  mkdir -p "$WORK/bins"
  ( cd "$D" && git checkout -q --detach "$MAIN" && rm -f build/ail-llm && ./run.sh build ) >"$WORK/logs/build-$MAIN.log" 2>&1 </dev/null
  [ -x "$D/build/ail-llm" ] || { say "build failed (logs/build-$MAIN.log)"; exit 1; }
  cp "$D/build/ail-llm" "$WORK/bins/ail-llm-$MAIN"; AIL_LLM="$WORK/bins/ail-llm-$MAIN"
fi
PIN=$(cd "$D" && git show "$MAIN:.ail-version" | cut -c1-9)
say "ail-llm $AIL_LLM (Ail-LLM $MAIN, AIL $PIN)"

# --- llama.cpp -----------------------------------------------------------------------------------------
if [ -z "${LLAMA_BENCH:-}" ]; then
  for b in "$HOME"/ail-scoreboard/llama.cpp/build-cpu-*/bin/llama-bench "$HOME"/ail-decode-bisect/llama.cpp/build-cpu/bin/llama-bench; do
    [ -x "$b" ] && LLAMA_BENCH="$b"
  done
fi
if [ -z "${LLAMA_BENCH:-}" ]; then
  command -v cmake >/dev/null || { say "cmake missing"; exit 1; }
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

# --- prompt ----------------------------------------------------------------------------------------------
PROMPT="$WORK/prompt.txt"
if [ -f "$HOME/ail-scoreboard/prompt.txt" ]; then cp "$HOME/ail-scoreboard/prompt.txt" "$PROMPT"
else
  for i in 1 2 3 4 5 6; do echo "The harbour town woke slowly that autumn. Fishing boats came in before dawn, their decks stacked with crates of mackerel and herring, and the gulls followed them past the breakwater in a loud white cloud. On the quay, the auction house opened its shutters at six, and buyers from the inland markets argued over prices while the ice machines hummed behind them. Part $i."; done >"$PROMPT"
fi

tg_of() { awk '{ if (match($0, /generated [0-9]+ tok in [0-9]+ ms \([0-9.]+/)) { s = substr($0, RSTART, RLENGTH); sub(/.*\(/, "", s); v = s } } END { print (v == "" ? "-" : v) }'; }
pt_of() { awk '{ for (i = 1; i <= NF; i++) if ($i == "prompt" && $(i+2) == "tok") p = $(i+1) } END { print (p == "" ? 425 : p) }'; }
ail_tg() { # model threads -> "ptok tg"
  local o; o=$(AIL_HUGE_PAGES=1 AIL_THREADS="$2" "$AIL_LLM" "$1" --prompt-file "$PROMPT" -n $((GEN + 1)) --act 8 --no-lookup 2>&1 </dev/null)
  echo "$o" >>"$LOG"; echo "$(echo "$o" | pt_of) $(echo "$o" | tg_of)"
}
llama_tg() { # model threads depth -> tg
  "$LLAMA_BENCH" -m "$1" -t "$2" -p 0 -n $GEN -d "$3" -r 1 --repack 0 -o csv 2>>"$LOG" </dev/null \
    | python3 -c 'import csv,sys; r=list(csv.DictReader(sys.stdin)); print(r[-1]["avg_ts"] if r else "-")' 2>/dev/null || echo "-"
}
best() { awk 'BEGIN{b="-"} {for (i = 1; i <= NF; i++) if ($i != "-" && (b == "-" || $i + 0 > b + 0)) b = $i} END{printf (b == "-" ? "-" : "%.1f"), b}'; }
profile() { # label file -- command...: run it, sample 6 s of its decode, keep the top of stack
  local label="$1" f="$2"; shift 3
  "$@" >/dev/null 2>&1 </dev/null &
  local pid=$!
  sleep 4
  if kill -0 "$pid" 2>/dev/null && command -v sample >/dev/null; then
    sample "$pid" 6 -file "$f" >/dev/null 2>&1
  fi
  kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
  { echo "#### $label"; echo '```'
    if [ -f "$f" ]; then awk '/Sort by top of stack/{on=1} on{print; n++} n>=28{exit}' "$f"; else echo "(no profile)"; fi
    echo '```'; } >>"$OUT.prof"
}

# --- models -----------------------------------------------------------------------------------------------
fetch() { # name url -> path (fetched into $WORK/models, marked for deletion)
  local p="$WORK/models/$1"
  [ -f "$p" ] && { echo "$p"; return; }
  local free; free=$(df -k "$WORK" | awk 'NR==2{print int($4/1048576)}')
  [ "$free" -lt 13 ] && { say "under 13 GB free, not fetching $1"; return; }
  say "fetching $1"
  curl -fsSL -o "$p.part" "$2" </dev/null && mv "$p.part" "$p" && echo "$p" && echo "$p" >>"$WORK/fetched.txt"
}
find_model() { # file -> path or ""
  for dd in "$HOME/ail-scoreboard/models" "$HOME/models" "$HOME/ail-train-work/models" "$HOME/ail-decode-bisect" "$WORK/models"; do
    [ -f "$dd/$1" ] && { echo "$dd/$1"; return; }
  done
}
: >"$WORK/fetched.txt"
M1=$(find_model qwen2.5-1.5b-instruct-q4_k_m.gguf); [ -n "$M1" ] || M1=$(fetch qwen2.5-1.5b-instruct-q4_k_m.gguf https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf)
M2=$(find_model Llama-3.2-1B-Instruct-Q4_K_M.gguf); [ -n "$M2" ] || M2=$(fetch Llama-3.2-1B-Instruct-Q4_K_M.gguf https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf)

{
  echo "# M2 decode ceiling probe, $(hostname -s), $STAMP"
  echo
  echo "Ail-LLM $MAIN (AIL $PIN), \`--act 8 --no-lookup\`, AIL_HUGE_PAGES=1, 425-token prompt file, 64 tokens. llama-bench --repack 0 -n 64 -d (prompt tokens)."
  echo "Probe: tools/ceiling/decode_read.c (no compute; stream = one region a token, spin/park = decode's row split, one region per product group)."
  echo
} >"$OUT"
: >"$OUT.prof"

for M in "$M1" "$M2"; do
  [ -n "$M" ] && [ -f "$M" ] || continue
  case "$M" in /Volumes/*) say "skipping $M (on /Volumes)"; continue;; esac
  name=$(basename "$M" .gguf)
  wait_quiet
  say "probe $name"
  AIL_HUGE_PAGES=1 AIL_THREADS=4 "$AIL_LLM" "$M" "Hello" -n 2 --act 8 >/dev/null 2>&1 </dev/null   # warm-up / page-in
  { echo "## $name"; echo; "$WORK/decode_read" "$M" 1,2,3,4,6,8 3 2>&1; echo; } >>"$OUT"
  wait_quiet
  say "timing $name"
  a1=""; a4=""; l1=""; l4=""; ptok=425
  r=0
  while [ "$r" -lt "$REPS" ]; do
    for t in 1 4; do
      set -- $(ail_tg "$M" "$t"); ptok=$1; v=$2
      lv=$(llama_tg "$M" "$t" "$ptok")
      if [ "$t" = 1 ]; then a1="$a1 $v"; l1="$l1 $lv"; else a4="$a4 $v"; l4="$l4 $lv"; fi
    done
    r=$((r + 1))
  done
  A1=$(echo "$a1" | best); A4=$(echo "$a4" | best); L1=$(echo "$l1" | best); L4=$(echo "$l4" | best)
  { echo "| decode tok/s | t1 | t4 |"; echo "|---|---|---|"
    echo "| ail-llm | $A1 | $A4 |"; echo "| llama.cpp | $L1 | $L4 |"; echo
    echo "(prompt $ptok tokens; runs: ail-llm t1$a1, t4$a4; llama.cpp t1$l1, t4$l4)"; echo; } >>"$OUT"
  say "profiles $name"
  profile "ail-llm $name t4" "$WORK/logs/sample-ail-$name-$STAMP.txt" -- env AIL_HUGE_PAGES=1 AIL_THREADS=4 "$AIL_LLM" "$M" --prompt-file "$PROMPT" -n 600 --act 8 --no-lookup
  profile "llama.cpp $name t4" "$WORK/logs/sample-llama-$name-$STAMP.txt" -- "$LLAMA_BENCH" -m "$M" -t 4 -p 0 -n 512 -r 5 --repack 0
done
[ "$BUSY" = 1 ] && echo "**Timed on a busy machine (3 h wait ran out): numbers are not valid.**" >>"$OUT"
{ echo "## Profiles (top of stack)"; echo; cat "$OUT.prof"; } >>"$OUT"
rm -f "$OUT.prof"
while read -r f; do [ -n "$f" ] && rm -f "$f" && say "deleted $f"; done <"$WORK/fetched.txt"
[ -d "$COPY_TO" ] || mkdir -p "$COPY_TO" 2>/dev/null
[ -d "$COPY_TO" ] && cp "$OUT" "$COPY_TO/" && say "copied to $COPY_TO"
say "done: $OUT"
cat "$OUT"
