#!/usr/bin/env bash
# Parity scoreboard: ail-llm against llama.cpp on this machine (macOS or Linux / WSL2).
#
#   bash run.sh [COMMIT]       Ail-LLM commit, branch or tag to build (default: origin/main)
#
# It sets itself up in $WORK (default ~/ail-scoreboard): clones Ail-LLM and builds it at COMMIT
# (with the AIL commit that COMMIT pins, or the AIL tree in $AIL), builds a CPU-only llama.cpp at
# $LLAMA_COMMIT unless $LLAMA_BENCH points at one, finds the standard models, waits for a quiet
# machine before each model, times both runners interleaved, and writes one Markdown table to
# $WORK/results/scoreboard-<host>-<date>.md (also printed at the end).
#
# Knobs (environment):
#   MODELS="dir1:dir2"   extra folders to look for the model files in (searched before the defaults)
#   MODEL_MAP=FILE       lines "name path" naming a file for a model (wins over the search)
#   ONLY="a,b"           only these model names (see the list below)
#   FETCH=1              download missing models from Hugging Face into $WORK/models (public files)
#   THREADS=N            the many-thread column (default: performance/physical cores)
#   REPS=N               runs of each runner, best taken (default 2)
#   AIL_ARGS="..."       ail-llm options (default: --act 8 --no-lookup)
#   AIL=PATH             an AIL checkout's ./ail to build with instead of the pinned one
#   LLAMA_BENCH=PATH     an existing llama-bench (CPU build, or it is run with -ngl 0 -nopo 1)
#   LLAMA_COMMIT=SHA     llama.cpp commit to build (default 6790357, the cloud tables' build)
#   QUIET_LOAD=3         load average to wait under; QUIET_MAX=10800 seconds to wait at most
#                        (WSL2: also Windows CPU under WIN_QUIET_PCT=25 and no Windows-side gate)
#   ALLOW_VOLUMES=1      macOS: time models under /Volumes too (default: skipped, copy them in)
set -u

COMMIT="${1:-origin/main}"
WORK="${WORK:-$HOME/ail-scoreboard}"
REPS="${REPS:-2}"
AIL_ARGS="${AIL_ARGS:---act 8 --no-lookup}"
LLAMA_COMMIT="${LLAMA_COMMIT:-6790357}"
QUIET_LOAD="${QUIET_LOAD:-3}"
QUIET_MAX="${QUIET_MAX:-10800}"
GEN=64
OS="$(uname -s)"
WSL=""; grep -qi microsoft /proc/version 2>/dev/null && WSL=1
HOST="$(hostname -s 2>/dev/null || hostname)"
STAMP="$(date -u +%Y-%m-%dT%H%MZ)"
mkdir -p "$WORK/results" "$WORK/models" "$WORK/logs"
LOG="$WORK/logs/run-$STAMP.log"
OUT="$WORK/results/scoreboard-$HOST-$STAMP.md"
say() { echo "[scoreboard] $*" | tee -a "$LOG" >&2; }

# The standard set: name, file patterns (lower case, shell globs, first match wins), and a public
# Hugging Face file for FETCH=1.
MODEL_LIST='
llama32-1b      *llama-3.2-1b*q4_k_m*.gguf|llama32-1b*q4km*.gguf                 bartowski/Llama-3.2-1B-Instruct-GGUF/Llama-3.2-1B-Instruct-Q4_K_M.gguf
smollm2-1.7b    *smollm2-1.7b*q4_k_m*.gguf|smollm2-17b*q4km*.gguf                bartowski/SmolLM2-1.7B-Instruct-GGUF/SmolLM2-1.7B-Instruct-Q4_K_M.gguf
gemma3-1b       *gemma-3-1b*q4_k_m*.gguf|gemma3-1b*q4km*.gguf                    bartowski/google_gemma-3-1b-it-GGUF/google_gemma-3-1b-it-Q4_K_M.gguf
gemma2-2b       *gemma-2-2b*q4_k_m*.gguf|gemma2-2b*q4km*.gguf                    bartowski/gemma-2-2b-it-GGUF/gemma-2-2b-it-Q4_K_M.gguf
phi35-mini      *phi-3.5-mini*q4_k_m*.gguf|phi35*q4km*.gguf                      bartowski/Phi-3.5-mini-instruct-GGUF/Phi-3.5-mini-instruct-Q4_K_M.gguf
qwen15-q4km     qwen2.5-1.5b-instruct-q4_k_m.gguf|*qwen2.5-1.5b*q4_k_m*.gguf|q4km.gguf   Qwen/Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-q4_k_m.gguf
qwen15-q8_0     qwen2.5-1.5b-instruct-q8_0.gguf|*qwen2.5-1.5b*q8_0*.gguf|q15-q8_0*.gguf  Qwen/Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-q8_0.gguf
qwen15-iq4_xs   *qwen2.5-1.5b*iq4_xs*.gguf|q15-iq4_xs*.gguf                      bartowski/Qwen2.5-1.5B-Instruct-GGUF/Qwen2.5-1.5B-Instruct-IQ4_XS.gguf
qwen15-q4_0     qwen2.5-1.5b-instruct-q4_0.gguf|*qwen2.5-1.5b*q4_0.gguf|q15-q4_0*.gguf   Qwen/Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-q4_0.gguf
qwen15-f16      qwen2.5-1.5b-instruct-fp16.gguf|*qwen2.5-1.5b*f16*.gguf|qwen15-f16*.gguf  Qwen/Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-fp16.gguf
gpt2            gpt2.q4_k_m.gguf|gpt2*q4km*.gguf|gpt2*q4_k_m*.gguf               QuantFactory/gpt2-GGUF/gpt2.Q4_K_M.gguf
bloom-560m      bloom-560m.q4_k_m.gguf|bloom-560m*q4*k*m*.gguf                   QuantFactory/bloom-560m-GGUF/bloom-560m.Q4_K_M.gguf
gemma4-e2b      *gemma-4-e2b*q4_k_m*.gguf|gemma4-e2b*q4km*.gguf                  unsloth/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-Q4_K_M.gguf
granite-h-350m  granite-4.0-h-350m*q4_k_m*.gguf|granh-350m*q4km*.gguf            ibm-granite/granite-4.0-h-350m-GGUF/granite-4.0-h-350m-Q4_K_M.gguf
qwen35-0.8b     qwen3.5-0.8b*q8_0*.gguf                                          ggml-org/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf
lfm2-1.2b       lfm2-1.2b-q4_k_m.gguf|lfm2-1.2b*q4_k_m*.gguf                     LiquidAI/LFM2-1.2B-GGUF/LFM2-1.2B-Q4_K_M.gguf
olmoe-1b-7b     *olmoe-1b-7b*q4_k_m*.gguf                                        bartowski/OLMoE-1B-7B-0924-Instruct-GGUF/OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf
'

lower() { echo "$1" | tr 'A-Z' 'a-z'; }

physical_cores() {
  if [ "$OS" = Darwin ]; then
    sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.physicalcpu
  else
    local n
    n=$(lscpu -p=core,socket 2>/dev/null | grep -v '^#' | sort -u | wc -l | tr -d ' ')
    [ -n "$n" ] && [ "$n" -gt 0 ] && echo "$n" || nproc
  fi
}
THREADS="${THREADS:-$(physical_cores)}"

load1() {
  if [ "$OS" = Darwin ]; then sysctl -n vm.loadavg | awk '{print $2}'; else cut -d' ' -f1 /proc/loadavg; fi
}

# Busy: a load average at or above QUIET_LOAD, or an AIL gate, fan-out shard or selftest running.
busy_reason() {
  local l
  l=$(load1)
  if awk -v l="$l" -v q="$QUIET_LOAD" 'BEGIN{exit !(l >= q)}'; then echo "load $l"; return; fi
  if pgrep -f 'mac-gate\.sh|win-gate|gate/fanout\.sh|ail selftest|self-host/run' >/dev/null 2>&1; then
    echo "an AIL gate is running"; return
  fi
  if [ -n "$WSL" ]; then
    # WSL2 sees only its own load: ask Windows for its CPU use and for a Windows-side gate.
    local w
    w=$(powershell.exe -NoProfile -Command '$c = (Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average; $g = @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match "win-gat[e]|self-hos[t]\\run" }).Count; "$c $g"' 2>/dev/null </dev/null | tr -d '\r')
    set -- $w
    if [ -n "${2:-}" ] && [ "$2" -gt 0 ]; then echo "an AIL gate is running on Windows"; return; fi
    if [ -n "${1:-}" ] && [ "$1" -ge "${WIN_QUIET_PCT:-25}" ]; then echo "Windows CPU at $1%"; return; fi
  fi
  echo ""
}

wait_quiet() {
  local waited=0 r
  while :; do
    r=$(busy_reason)
    [ -z "$r" ] && return 0
    if [ "$waited" -ge "$QUIET_MAX" ]; then say "still busy after ${QUIET_MAX}s ($r)"; return 1; fi
    [ $((waited % 300)) -eq 0 ] && say "waiting for a quiet machine: $r"
    sleep 30; waited=$((waited + 30))
  done
}

# --- Ail-LLM at COMMIT ---------------------------------------------------------------------------
setup_ail_llm() {
  local d="$WORK/Ail-LLM"
  if [ ! -d "$d/.git" ]; then
    say "cloning Ail-LLM"
    git clone -q "${AILLLM_URL:-https://github.com/kksimp/Ail-LLM.git}" "$d" || { say "clone failed"; exit 1; }
  fi
  ( cd "$d" && git fetch -q origin && git checkout -q --detach "$COMMIT" ) || { say "no commit $COMMIT"; exit 1; }
  AILLLM_SHA=$(cd "$d" && git rev-parse --short HEAD)
  say "building Ail-LLM $AILLLM_SHA (log $WORK/logs/build-$AILLLM_SHA.log)"
  rm -f "$d/build/ail-llm"
  if [ -n "${AIL:-}" ]; then
    ( cd "$d" && AIL="$AIL" ./run.sh build ) >"$WORK/logs/build-$AILLLM_SHA.log" 2>&1 </dev/null
  else
    ( cd "$d" && ./run.sh build ) >"$WORK/logs/build-$AILLLM_SHA.log" 2>&1 </dev/null
  fi
  [ -x "$d/build/ail-llm" ] || { say "build failed, see the log"; exit 1; }
  BIN="$d/build/ail-llm"
  AIL_PIN=$(cat "$d/.ail-version" 2>/dev/null | cut -c1-9)
}

# --- llama.cpp -----------------------------------------------------------------------------------
setup_llama() {
  LLAMA_FLAGS="--repack 0"
  if [ -n "${LLAMA_BENCH:-}" ]; then
    LB="$LLAMA_BENCH"
    # A GPU build: keep every layer and op on the CPU.
    LLAMA_FLAGS="$LLAMA_FLAGS -ngl 0 -nopo 1"
    LLAMA_SHA="given"
    return
  fi
  local d="$WORK/llama.cpp" b="$WORK/llama.cpp/build-cpu-$LLAMA_COMMIT"
  if [ ! -x "$b/bin/llama-bench" ]; then
    command -v cmake >/dev/null || { say "cmake is missing: install it (brew install cmake / apt install cmake) or set LLAMA_BENCH"; exit 1; }
    [ -d "$d/.git" ] || git clone -q --filter=blob:none https://github.com/ggml-org/llama.cpp "$d"
    ( cd "$d" && git fetch -q origin && git checkout -q --detach "$LLAMA_COMMIT" ) || { say "no llama.cpp commit $LLAMA_COMMIT"; exit 1; }
    say "building llama.cpp $LLAMA_COMMIT (CPU only, native)"
    ( cd "$d" && cmake -S . -B "$b" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF -DGGML_CUDA=OFF \
        -DGGML_VULKAN=OFF -DGGML_BLAS=OFF -DLLAMA_CURL=OFF -DGGML_NATIVE=ON \
      && cmake --build "$b" --target llama-bench -j ) >"$WORK/logs/llama-build.log" 2>&1
    [ -x "$b/bin/llama-bench" ] || { say "llama.cpp build failed: $WORK/logs/llama-build.log"; exit 1; }
  fi
  LB="$b/bin/llama-bench"
  LLAMA_SHA="$LLAMA_COMMIT"
}

# --- Models --------------------------------------------------------------------------------------
search_dirs() {
  local IFS=:
  for x in ${MODELS:-}; do echo "$x"; done
  echo "$WORK/models"; echo "$HOME/models"; echo "$HOME/ail-train-work/models"
  echo "$HOME/ail-train-work"; echo "/mnt/e/AIL/models"; echo "/mnt/e/AIL/models/formats"
}

find_model() { # name patterns
  local name="$1" pats="$2" p f dir
  if [ -n "${MODEL_MAP:-}" ] && [ -f "$MODEL_MAP" ]; then
    f=$(awk -v n="$name" '$1 == n {print $2}' "$MODEL_MAP")
    [ -n "$f" ] && [ -f "$f" ] && { echo "$f"; return; }
  fi
  local IFS='|'
  for p in $pats; do
    while IFS= read -r dir; do
      [ -d "$dir" ] || continue
      for f in "$dir"/*.gguf; do
        [ -f "$f" ] || continue
        case "$(lower "$(basename "$f")")" in $p) echo "$f"; return;; esac
      done
    done <<EOF
$(search_dirs)
EOF
  done
}

fetch_model() { # name hfpath
  local repo file url dest free
  repo=$(dirname "$2"); file=$(basename "$2"); dest="$WORK/models/$file"
  if [ "$OS" = Darwin ]; then free=$(df -g "$WORK" | awk 'NR==2{print $4}'); else free=$(df -BG "$WORK" | awk 'NR==2{gsub("G","",$4); print $4}'); fi
  if [ "${free:-0}" -lt 16 ]; then say "not fetching $1: under 16 GB free"; return 1; fi
  url="https://huggingface.co/$repo/resolve/main/$file"
  say "fetching $1 ($url)"
  curl -fsSL -o "$dest.part" "$url" </dev/null && mv "$dest.part" "$dest" && echo "$dest"
}

# --- Timing --------------------------------------------------------------------------------------
PROMPT="$WORK/prompt.txt"
write_prompt() {
  cat >"$PROMPT" <<'EOF'
The harbour town woke slowly that autumn. Fishing boats came in before dawn, their decks stacked with crates of mackerel and herring, and the gulls followed them past the breakwater in a loud white cloud. On the quay, the auction house opened its shutters at six, and buyers from the inland markets argued over prices while the ice machines hummed behind them. By eight the cafes were full of people reading the morning papers, which that week were mostly about the new railway line, the price of diesel and a dispute between the council and the ferry company over the timetable for the winter months.
Further up the hill, the old school had been turned into a library and a small museum. Its collection was modest: a few ship models, a wall of photographs from the great storm of the last century, the logbooks of the lifeboat station and a cabinet of instruments that nobody could quite identify. Volunteers ran it on weekdays, and the most popular exhibit was a map of the coast drawn by a lighthouse keeper who had spent forty years measuring the tides and recording every wreck he saw.
In the evenings the town changed again. Lights came on along the promenade, the fish restaurants set out their tables, and a brass band practised in the hall behind the church. Visitors walked out to the end of the pier to watch the sun go down over the islands, and the locals complained, as they always did, that the summer people had stayed too long. Yet everyone agreed that the season had been a good one, better than the year before, and that the town would need every bit of that money once the gales arrived and the roads to the north were closed by snow.
The council met on Thursday to discuss the harbour wall. Engineers had found cracks in the older section, and repairs would take most of the winter. Some members wanted to raise the harbour dues to pay for it; others argued that the boats could not afford another increase after a difficult year. The meeting ran late, and in the end they agreed only to ask for more estimates and to meet again in a month.
EOF
}

# One ail-llm run: prints "pp_tok pp_tps tg_tps".
ail_run() { # model threads
  local o
  o=$(AIL_HUGE_PAGES=1 AIL_THREADS="$2" AIL_LLM_IGNORE_EOS=1 "$BIN" "$1" --prompt-file "$PROMPT" -n $((GEN + 1)) $AIL_ARGS 2>&1 </dev/null)
  echo "$o" >>"$LOG"
  echo "$o" | awk '
    /prompt [0-9]+ tok in/ { for (i = 1; i <= NF; i++) { if ($i == "prompt" && $(i+2) == "tok") pt = $(i+1); } }
    { if (match($0, /prompt [0-9]+ tok in [0-9]+ ms \([0-9.]+/)) { s = substr($0, RSTART, RLENGTH); sub(/.*\(/, "", s); pp = s }
      if (match($0, /generated [0-9]+ tok in [0-9]+ ms \([0-9.]+/)) { s = substr($0, RSTART, RLENGTH); sub(/.*\(/, "", s); tg = s } }
    END { if (pt == "") pt = 400; print pt, (pp == "" ? "-" : pp), (tg == "" ? "-" : tg) }'
}

# One llama-bench test: prints tok/s or "-".
llama_run() { # model threads args...
  local m="$1" t="$2"; shift 2
  local o
  o=$("$LB" -m "$m" -t "$t" -r 1 -o csv $LLAMA_FLAGS "$@" 2>>"$LOG" </dev/null)
  echo "$o" >>"$LOG"
  echo "$o" | python3 -c '
import csv, sys
rows = list(csv.DictReader(sys.stdin))
print(rows[-1]["avg_ts"] if rows and rows[-1].get("avg_ts") else "-")' 2>/dev/null || echo "-"
}

best() { awk 'BEGIN{b="-"} {for (i = 1; i <= NF; i++) if ($i != "-" && (b == "-" || $i + 0 > b + 0)) b = $i} END{print b}'; }
ratio() { awk -v a="$1" -v b="$2" 'BEGIN{ if (a == "-" || b == "-" || b + 0 == 0) { print "-"; exit } r = a / b; s = sprintf("%.2f", r); if (r < 1.0) s = "**" s "**"; print s }'; }
fmt() { awk -v a="$1" 'BEGIN{ if (a == "-") print "-"; else if (a + 0 >= 100) printf "%.0f\n", a; else printf "%.1f\n", a }'; }

# --- Main ----------------------------------------------------------------------------------------
say "work dir $WORK, threads 1 and $THREADS, $REPS runs each, log $LOG"
command -v python3 >/dev/null || { say "python3 is missing"; exit 1; }
setup_ail_llm
setup_llama
write_prompt

ROWS=""
MISSING=""
SKIPPED=""
echo "$MODEL_LIST" | while read -r name pats hf; do [ -n "$name" ] && echo "$name $pats $hf"; done >"$WORK/.models"
while read -r name pats hf; do
  if [ -n "${ONLY:-}" ] && ! echo ",$ONLY," | grep -q ",$name,"; then continue; fi
  f=$(find_model "$name" "$pats")
  if [ -z "$f" ] && [ "${FETCH:-0}" = 1 ]; then f=$(fetch_model "$name" "$hf"); fi
  if [ -z "$f" ]; then MISSING="$MISSING $name"; continue; fi
  case "$f" in /Volumes/*) if [ "$OS" = Darwin ] && [ "${ALLOW_VOLUMES:-0}" != 1 ]; then SKIPPED="$SKIPPED $name(on /Volumes)"; continue; fi;; esac
  # WSL2: Windows drives (/mnt/<letter>, 9P drvfs) page in far slower than ext4 and cut ail-llm's
  # prompt speed by up to 3x (2026-12-18, Eva's PC). Time from a copy on ext4 (LOCAL_COPY=0: as is).
  if [ -n "$WSL" ] && [ "${LOCAL_COPY:-1}" = 1 ]; then
    case "$f" in /mnt/[a-z]/*)
      mkdir -p "$WORK/models"
      lc="$WORK/models/$(basename "$f")"
      if [ ! -f "$lc" ] || [ "$(stat -c %s "$lc")" != "$(stat -c %s "$f")" ]; then
        say "$name: copying to ext4 ($lc)"
        cp "$f" "$lc.part" && mv "$lc.part" "$lc"
      fi
      [ -f "$lc" ] && f="$lc";;
    esac
  fi
  say "$name: $f"
  wait_quiet || { SKIPPED="$SKIPPED $name(busy)"; continue; }
  # Warm-up, untimed: the file into the page cache, the binaries' pages in.
  AIL_THREADS="$THREADS" "$BIN" "$f" "Hello" -n 1 $AIL_ARGS >/dev/null 2>&1 </dev/null
  llama_run "$f" "$THREADS" -p 16 -n 0 >/dev/null
  # Interleaved: for each run, ours then llama.cpp at 1 thread, then at THREADS.
  a1p=""; a1g=""; aNp=""; aNg=""; l1p=""; l1g=""; lNp=""; lNg=""; ptok=400
  r=0
  while [ "$r" -lt "$REPS" ]; do
    for t in 1 "$THREADS"; do
      wait_quiet || break
      set -- $(ail_run "$f" "$t"); ptok=$1
      lp=$(llama_run "$f" "$t" -p "$ptok" -n 0)
      lg=$(llama_run "$f" "$t" -p 0 -n "$GEN" -d "$ptok")
      if [ "$t" = 1 ]; then a1p="$a1p $2"; a1g="$a1g $3"; l1p="$l1p $lp"; l1g="$l1g $lg"
      else aNp="$aNp $2"; aNg="$aNg $3"; lNp="$lNp $lp"; lNg="$lNg $lg"; fi
    done
    r=$((r + 1))
  done
  row="| $name | $ptok"
  for pair in "$a1p|$l1p" "$aNp|$lNp" "$a1g|$l1g" "$aNg|$lNg"; do
    A=$(echo "${pair%%|*}" | best); L=$(echo "${pair##*|}" | best)
    row="$row | $(fmt "$A") / $(fmt "$L") | $(ratio "$A" "$L")"
  done
  ROWS="$ROWS$row |
"
  echo "$row |" >&2
done <"$WORK/.models"

CPU=$( [ "$OS" = Darwin ] && sysctl -n machdep.cpu.brand_string || awk -F: '/model name/{print $2; exit}' /proc/cpuinfo )
{
  echo "# Parity scoreboard: ail-llm against llama.cpp, $HOST, $STAMP"
  echo
  echo "Machine: $CPU ($OS), threads 1 and $THREADS. Ail-LLM $AILLLM_SHA (AIL pin ${AIL_PIN:-?}${AIL:+, AIL tree $AIL}), \`$AIL_ARGS\`, AIL_HUGE_PAGES=1."
  echo "llama.cpp $LLAMA_SHA llama-bench \`$LLAMA_FLAGS\`. Prompt: the same text file (its token count per model in the second column; llama-bench -p uses that count). Decode: $GEN tokens after the prompt (llama-bench -n $GEN -d that count)."
  echo "Best of $REPS interleaved runs. Cells: ours / llama.cpp tok/s, then the ratio; **bold** is under 1.0. Waited for load under $QUIET_LOAD and no AIL gate before each model."
  echo
  echo "| model | prompt tok | pp t1 | ratio | pp t$THREADS | ratio | tg t1 | ratio | tg t$THREADS | ratio |"
  echo "|---|---|---|---|---|---|---|---|---|---|"
  printf "%s" "$ROWS"
  echo
  [ -n "$MISSING" ] && echo "Missing (not found; FETCH=1 downloads them):$MISSING"
  [ -n "$SKIPPED" ] && echo "Skipped:$SKIPPED"
} >"$OUT"
echo
cat "$OUT"
say "table written to $OUT"
