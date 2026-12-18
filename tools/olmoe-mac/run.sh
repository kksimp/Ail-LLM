#!/usr/bin/env bash
# OLMoE-1B-7B on the Mac CPU: ail-llm against llama.cpp at 1 thread and THREADS, with memory, stage
# times, a few A/B switches and two profiles (prompt and decode). Self-setting-up; reuses the
# scoreboard's work dir (~/ail-scoreboard: its Ail-LLM clone, llama.cpp build and models).
#
#   bash run.sh [COMMIT]     Ail-LLM commit to build (default origin/main, with the AIL it pins)
#
# Knobs: MODEL=PATH (the OLMoE GGUF; else searched like the scoreboard), THREADS (default: P-cores),
# REPS (default 2), AIL=PATH (an AIL tree's ./ail), LLAMA_BENCH=PATH, QUIET_LOAD=3, QUIET_MAX=10800.
# Writes ~/ail-scoreboard/results/olmoe-<host>-<time>.md (and its raw log beside it) and prints it.
set -u
COMMIT="${1:-origin/main}"
WORK="${WORK:-$HOME/ail-scoreboard}"
REPS="${REPS:-2}"
LLAMA_COMMIT="${LLAMA_COMMIT:-6790357}"
QUIET_LOAD="${QUIET_LOAD:-3}"
QUIET_MAX="${QUIET_MAX:-10800}"
GEN=64
OS="$(uname -s)"
HOST="$(hostname -s 2>/dev/null || hostname)"
STAMP="$(date -u +%Y-%m-%dT%H%MZ)"
mkdir -p "$WORK/results" "$WORK/models" "$WORK/logs"
OUT="$WORK/results/olmoe-$HOST-$STAMP.md"
RAW="$WORK/results/olmoe-$HOST-$STAMP.raw.txt"
LOG="$WORK/logs/olmoe-$STAMP.log"
say() { echo "[olmoe] $*" | tee -a "$LOG" >&2; }
note() { echo "$*" >>"$OUT.body"; }
: >"$OUT.body"; : >"$RAW"

if [ "$OS" = Darwin ]; then
  THREADS="${THREADS:-$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.physicalcpu)}"
else
  THREADS="${THREADS:-$(nproc)}"
fi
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

# --- Ail-LLM ---
d="$WORK/Ail-LLM"
[ -d "$d/.git" ] || git clone -q https://github.com/kksimp/Ail-LLM.git "$d" || { say "clone failed"; exit 1; }
( cd "$d" && git fetch -q origin && git checkout -q --detach "$COMMIT" ) || { say "no commit $COMMIT"; exit 1; }
SHA=$(cd "$d" && git rev-parse --short HEAD)
say "building Ail-LLM $SHA"
rm -f "$d/build/ail-llm"
( cd "$d" && if [ -n "${AIL:-}" ]; then AIL="$AIL" ./run.sh build; else ./run.sh build; fi ) >"$WORK/logs/olmoe-build-$SHA.log" 2>&1 </dev/null
[ -x "$d/build/ail-llm" ] || { say "build failed: $WORK/logs/olmoe-build-$SHA.log"; exit 1; }
BIN="$d/build/ail-llm"
PIN=$(cut -c1-9 "$d/.ail-version" 2>/dev/null)

# --- llama.cpp (CPU only) ---
LFLAGS="--repack 0"
if [ -n "${LLAMA_BENCH:-}" ]; then LB="$LLAMA_BENCH"; LFLAGS="$LFLAGS -ngl 0 -nopo 1"; else
  ld="$WORK/llama.cpp"; lb="$ld/build-cpu-$LLAMA_COMMIT"
  if [ ! -x "$lb/bin/llama-bench" ]; then
    command -v cmake >/dev/null || { say "cmake missing (brew install cmake) or set LLAMA_BENCH"; exit 1; }
    [ -d "$ld/.git" ] || git clone -q --filter=blob:none https://github.com/ggml-org/llama.cpp "$ld"
    ( cd "$ld" && git fetch -q origin && git checkout -q --detach "$LLAMA_COMMIT" ) || exit 1
    say "building llama.cpp $LLAMA_COMMIT (CPU only)"
    ( cd "$ld" && cmake -S . -B "$lb" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF \
        -DGGML_BLAS=OFF -DLLAMA_CURL=OFF -DGGML_NATIVE=ON && cmake --build "$lb" --target llama-bench -j ) >"$WORK/logs/llama-build.log" 2>&1
  fi
  LB="$lb/bin/llama-bench"
fi
[ -x "$LB" ] || { say "no llama-bench"; exit 1; }

# --- the model ---
M="${MODEL:-}"
if [ -z "$M" ]; then
  for dir in "$WORK/models" "$HOME/models" "$HOME/ail-train-work/models" "$HOME/ail-train-work"; do
    for f in "$dir"/*.gguf; do
      [ -f "$f" ] || continue
      case "$(basename "$f" | tr 'A-Z' 'a-z')" in *olmoe-1b-7b*q4_k_m*.gguf) M="$f"; break 2;; esac
    done
  done
fi
[ -n "$M" ] && [ -f "$M" ] || { say "OLMoE Q4_K_M not found: set MODEL=path"; exit 1; }
case "$M" in /Volumes/*) say "model is under /Volumes: copy it to the internal disk first"; exit 1;; esac
say "model $M"

PROMPT="$WORK/olmoe-prompt.txt"
cat >"$PROMPT" <<'P'
The harbour town woke slowly that autumn. Fishing boats came in before dawn, their decks stacked with crates of mackerel and herring, and the gulls followed them past the breakwater in a loud white cloud. On the quay, the auction house opened its shutters at six, and buyers from the inland markets argued over prices while the ice machines hummed behind them. By eight the cafes were full of people reading the morning papers, which that week were mostly about the new railway line, the price of diesel and a dispute between the council and the ferry company over the timetable for the winter months.
Further up the hill, the old school had been turned into a library and a small museum. Its collection was modest: a few ship models, a wall of photographs from the great storm of the last century, the logbooks of the lifeboat station and a cabinet of instruments that nobody could quite identify. Volunteers ran it on weekdays, and the most popular exhibit was a map of the coast drawn by a lighthouse keeper who had spent forty years measuring the tides and recording every wreck he saw.
In the evenings the town changed again. Lights came on along the promenade, the fish restaurants set out their tables, and a brass band practised in the hall behind the church. Visitors walked out to the end of the pier to watch the sun go down over the islands, and the locals complained, as they always did, that the summer people had stayed too long. Yet everyone agreed that the season had been a good one, better than the year before, and that the town would need every bit of that money once the gales arrived and the roads to the north were closed by snow.
The council met on Thursday to discuss the harbour wall. Engineers had found cracks in the older section, and repairs would take most of the winter. Some members wanted to raise the harbour dues to pay for it; others argued that the boats could not afford another increase after a difficult year. The meeting ran late, and in the end they agreed only to ask for more estimates and to meet again in a month.
P

TIMEL="/usr/bin/time -l"; [ "$OS" = Darwin ] || TIMEL="/usr/bin/time -v"
[ -x /usr/bin/time ] || TIMEL=""
mem_state() {
  if [ "$OS" = Darwin ]; then
    echo "swap: $(sysctl -n vm.swapusage)"
    memory_pressure -Q 2>/dev/null | tail -1
    vm_stat | egrep 'Pages (free|active|inactive|wired|occupied by compressor)|Swapins|Swapouts|Pageins|Pageouts'
  else free -m; fi
}
# ours: one run; prints "ptok pp tg rssMB faults" and keeps the output in RAW
ours() { # label threads env... (then -- extra args)
  local label="$1" t="$2"; shift 2
  local envs=() extra=()
  while [ $# -gt 0 ] && [ "$1" != "--" ]; do envs+=("$1"); shift; done
  [ "${1:-}" = "--" ] && shift
  extra=("$@")
  local o
  o=$(env AIL_HUGE_PAGES=1 AIL_THREADS="$t" AIL_LLM_IGNORE_EOS=1 ${envs[@]+"${envs[@]}"} $TIMEL "$BIN" "$M" --prompt-file "$PROMPT" -n $((GEN + 1)) --no-lookup ${extra[@]+"${extra[@]}"} 2>&1 </dev/null)
  { echo "=== ours $label t$t ${envs[*]-} ${extra[*]-}"; echo "$o"; } >>"$RAW"
  echo "$o" | awk '
    { if (match($0, /prompt [0-9]+ tok in [0-9]+ ms \([0-9.]+/)) { s = substr($0, RSTART, RLENGTH); split(s, a, " "); pt = a[2]; sub(/.*\(/, "", s); pp = s }
      if (match($0, /generated [0-9]+ tok in [0-9]+ ms \([0-9.]+/)) { s = substr($0, RSTART, RLENGTH); sub(/.*\(/, "", s); tg = s } }
    /maximum resident set size/ { r = $1; if (r > 1e7) r = r / 1048576; else r = r / 1024 }
    /Maximum resident set size/ { r = $NF / 1024 }
    /page faults$|Major \(requiring I\/O\) page faults/ { f = $1; if ($NF ~ /^[0-9]+$/ && $1 !~ /^[0-9]+$/) f = $NF }
    END { printf "%s %s %s %s %s\n", (pt == "" ? "-" : pt), (pp == "" ? "-" : pp), (tg == "" ? "-" : tg), (r == "" ? "-" : sprintf("%.0f", r)), (f == "" ? "-" : f) }'
}
llama() { # threads args...
  local t="$1"; shift
  local o
  o=$($TIMEL "$LB" -m "$M" -t "$t" -r 1 -o csv $LFLAGS "$@" 2>"$WORK/.lerr" </dev/null)
  { echo "=== llama t$t $*"; echo "$o"; cat "$WORK/.lerr"; } >>"$RAW"
  local ts rss
  ts=$(echo "$o" | python3 -c 'import csv,sys; r=list(csv.DictReader(sys.stdin)); print("%.2f" % float(r[-1]["avg_ts"]) if r and r[-1].get("avg_ts") else "-")' 2>/dev/null || echo "-")
  rss=$(awk '/maximum resident set size/{r=$1; if (r > 1e7) r = r / 1048576; else r = r / 1024; printf "%.0f", r} /Maximum resident set size/{printf "%.0f", $NF/1024}' "$WORK/.lerr")
  echo "$ts ${rss:--}"
}
best() { awk 'BEGIN{b="-"} {for (i = 1; i <= NF; i++) if ($i != "-" && (b == "-" || $i + 0 > b + 0)) b = $i} END{print b}'; }
ratio() { awk -v a="$1" -v b="$2" 'BEGIN{ if (a == "-" || b == "-" || b + 0 == 0) print "-"; else printf "%.2f", a / b }'; }

# --- run ---
CPU=$( [ "$OS" = Darwin ] && sysctl -n machdep.cpu.brand_string || awk -F: '/model name/{print $2; exit}' /proc/cpuinfo )
MEMGB=$( [ "$OS" = Darwin ] && echo $(( $(sysctl -n hw.memsize) / 1073741824 )) || free -g | awk 'NR==2{print $2}' )
say "Ail-LLM $SHA (AIL $PIN), $CPU, ${MEMGB} GB, threads 1 and $THREADS"
{ echo "=== memory before"; mem_state; } >>"$RAW"
wait_quiet || exit 1
# warm-up: the file into the page cache
AIL_THREADS="$THREADS" "$BIN" "$M" "Hello" -n 1 --act 8 --no-lookup >/dev/null 2>&1 </dev/null
"$LB" -m "$M" -t "$THREADS" -r 1 -p 16 -n 0 $LFLAGS >/dev/null 2>&1 </dev/null
{ echo "=== memory after warm-up"; mem_state; } >>"$RAW"

note "| run | threads | prompt tok/s | decode tok/s | peak RSS MB | page faults |"
note "|---|---|---|---|---|---|"
r=0; A1p=""; A1g=""; ANp=""; ANg=""; L1p=""; L1g=""; LNp=""; LNg=""; PT=438
while [ "$r" -lt "$REPS" ]; do
  for t in 1 "$THREADS"; do
    wait_quiet || break
    set -- $(ours "act8" "$t" -- --act 8); PT=$1
    note "| ours --act 8 (round $((r+1))) | $t | $2 | $3 | $4 | $5 |"
    if [ "$t" = 1 ]; then A1p="$A1p $2"; A1g="$A1g $3"; else ANp="$ANp $2"; ANg="$ANg $3"; fi
    set -- $(llama "$t" -p "$PT" -n 0); lp=$1; lr1=$2
    set -- $(llama "$t" -p 0 -n "$GEN" -d "$PT"); lg=$1
    note "| llama.cpp (round $((r+1))) | $t | $lp | $lg | $lr1 | |"
    if [ "$t" = 1 ]; then L1p="$L1p $lp"; L1g="$L1g $lg"; else LNp="$LNp $lp"; LNg="$LNg $lg"; fi
  done
  r=$((r + 1))
done
{ echo "=== memory after main runs"; mem_state; } >>"$RAW"
# A/B switches at THREADS (one run each)
for v in "exact::" "moe-batch-off:AIL_LLM_MOE_BATCH=0:--act 8" "glue-off:AIL_LLM_CPU_GLUE=0:--act 8" "no-huge:AIL_HUGE_PAGES=0:--act 8"; do
  name=${v%%:*}; rest=${v#*:}; e=${rest%%:*}; a=${rest#*:}
  wait_quiet || break
  set -- $(ours "$name" "$THREADS" ${e:+$e} -- $a)
  note "| ours $name | $THREADS | $2 | $3 | $4 | $5 |"
done
# stage times
for t in 1 "$THREADS"; do
  wait_quiet || break
  o=$(AIL_HUGE_PAGES=1 AIL_THREADS="$t" AIL_LLM_TIME_PROMPT=1 "$BIN" "$M" --prompt-file "$PROMPT" -n 2 --no-lookup --act 8 2>&1 </dev/null | grep -E "^passes|^ all|experts")
  STAGES="${STAGES:-}
t$t: $o"
done
# profiles with `sample` (macOS) during the prompt and during decode, THREADS threads
prof() { # label delay seconds args...
  local label="$1" delay="$2" secs="$3"; shift 3
  [ "$OS" = Darwin ] || return 0
  AIL_HUGE_PAGES=1 AIL_THREADS="$THREADS" AIL_LLM_IGNORE_EOS=1 "$BIN" "$M" "$@" --no-lookup --act 8 >/dev/null 2>&1 </dev/null &
  local pid=$!
  sleep "$delay"
  sample "$pid" "$secs" -file "$WORK/results/olmoe-$STAMP-$label.sample.txt" >/dev/null 2>&1
  wait "$pid"
}
cat "$PROMPT" "$PROMPT" "$PROMPT" >"$WORK/olmoe-prompt3.txt"
wait_quiet && prof prompt 3 6 --prompt-file "$WORK/olmoe-prompt3.txt" -n 1
wait_quiet && prof decode 6 6 "Write a long story about a lighthouse keeper." -n 400
{ echo "=== memory at end"; mem_state; } >>"$RAW"

# --- write ---
B() { echo "$1" | best; }
{
  echo "# OLMoE-1B-7B Q4_K_M on $HOST, $STAMP"
  echo
  echo "Machine: $CPU, ${MEMGB} GB. Ail-LLM $SHA (AIL pin $PIN), \`--no-lookup\`, AIL_HUGE_PAGES=1. llama.cpp llama-bench \`$LFLAGS\` (CPU only). Prompt $PT tokens; decode $GEN tokens after it. Best of $REPS interleaved."
  echo
  echo "| | pp t1 | pp t$THREADS | tg t1 | tg t$THREADS |"
  echo "|---|---|---|---|---|"
  echo "| ours --act 8 | $(B "$A1p") | $(B "$ANp") | $(B "$A1g") | $(B "$ANg") |"
  echo "| llama.cpp | $(B "$L1p") | $(B "$LNp") | $(B "$L1g") | $(B "$LNg") |"
  echo "| ratio | $(ratio "$(B "$A1p")" "$(B "$L1p")") | $(ratio "$(B "$ANp")" "$(B "$LNp")") | $(ratio "$(B "$A1g")" "$(B "$L1g")") | $(ratio "$(B "$ANg")" "$(B "$LNg")") |"
  echo
  echo "## Every run"
  echo
  cat "$OUT.body"
  echo
  echo "## Prompt stages (AIL_LLM_TIME_PROMPT=1)"
  echo
  echo '```'
  echo "${STAGES:-}"
  echo '```'
  echo
  echo "## Memory"
  echo
  echo '```'
  awk '/^=== memory/{p=1} /^=== (ours|llama)/{p=0} p' "$RAW"
  echo '```'
  for label in prompt decode; do
    f="$WORK/results/olmoe-$STAMP-$label.sample.txt"
    [ -f "$f" ] || continue
    echo
    echo "## Profile: $label (sample, top of stack)"
    echo
    echo '```'
    awk '/Sort by top of stack/{p=1} p' "$f" | head -45
    echo '```'
  done
  echo
  echo "Raw output: $RAW; full profiles: $WORK/results/olmoe-$STAMP-*.sample.txt"
} >"$OUT"
rm -f "$OUT.body"
cat "$OUT"
say "written $OUT"
