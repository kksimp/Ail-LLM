#!/usr/bin/env bash
# quant-cpu PC job (2026-12-18): why small Llama-style models' prompt at 1 thread is ~0.6x llama.cpp on Zen 3.
#
#   bash run.sh            (WSL2 or Linux; sets itself up in $WORK, default ~/zen3-pp1; mount may be noexec: use bash)
#
# The cloud Xeon (AVX2 kernels, AIL_VNNI=0) has ours AHEAD at 1 thread (SmolLM2 1.16x, Llama 3.2 1B 1.24x); on the PC
# ours runs at the cloud's speed while llama.cpp runs 1.7x faster. Suspect: the Q4_K prompt kernel (vec_rq4k_a2, 67% of
# the time) is ~3 KB of unrolled code a row, and Zen 3 decodes 16 bytes a clock when a loop misses its op cache.
# Builds: "main" = Ail-LLM 5b9ca0a on its pinned AIL 7c606aa2; "roll" = the same with AIL test branch
# claude/rq4k-roll-zen3 (0ffc05fd3: the AVX2 Q4_K column-group loop and Q6_K group loop rolled, same logits; 0-8% slower on the Xeon).
# Runs at 1 thread, 3 interleaved rounds, best taken: main, roll, main AIL_CPU_GEMM=0 (two-pass Q4_K kernels),
# main AIL_LLM_CPU_GLUE=0, llama-bench --repack 0. Then a cpu-clock perf profile of main if perf exists.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${WORK:-$HOME/zen3-pp1}"; mkdir -p "$WORK"; cd "$WORK"
LOG="$WORK/log.txt"; OUT="$WORK/result.md"; : > "$LOG"
say() { echo "[zen3-pp1] $*" | tee -a "$LOG" >&2; }
LLMC=5b9ca0a; AILROLL=0ffc05fd3
PROMPT="$HERE/prompt.txt"; [ -f "$PROMPT" ] || { say "missing $PROMPT"; exit 1; }
cp "$PROMPT" "$WORK/prompt.txt"; PROMPT="$WORK/prompt.txt"

getrepo() { # dir url ref
  [ -d "$1/.git" ] || git clone -q "$2" "$1" || { say "clone $2 failed"; exit 1; }
  ( cd "$1" && git fetch -q origin "$3" 2>/dev/null; git fetch -q origin && git checkout -q --detach "$3" 2>/dev/null || git checkout -q --detach FETCH_HEAD ) || { say "no $3 in $2"; exit 1; }
}
getrepo llm https://github.com/kksimp/Ail-LLM.git $LLMC
PIN=$(cat llm/.ail-version)
getrepo ail-pin https://github.com/kksimp/ail.git "$PIN"
getrepo ail-roll https://github.com/kksimp/ail.git claude/rq4k-roll-zen3
( cd ail-roll && git checkout -q --detach $AILROLL ) || { say "no $AILROLL"; exit 1; }
for b in main roll; do
  if [ ! -x "$WORK/ail-llm-$b" ]; then
    a=$([ $b = main ] && echo ail-pin || echo ail-roll)
    say "building $b (takes a while the first time)"
    ( cd llm && rm -f build/ail-llm && AIL="$WORK/$a/ail" ./run.sh build ) >>"$LOG" 2>&1
    cp llm/build/ail-llm "$WORK/ail-llm-$b" 2>/dev/null || { say "build $b failed: $LOG"; exit 1; }
  fi
done

LB="${LLAMA_BENCH:-}"
[ -z "$LB" ] && LB=$(ls -d $HOME/ail-scoreboard/llama.cpp/build-cpu-*/bin/llama-bench 2>/dev/null | head -1)
[ -x "${LB:-}" ] || { say "no llama-bench: set LLAMA_BENCH=path"; exit 1; }
LFLAGS="--repack 0"; [ -n "${LLAMA_BENCH:-}" ] && LFLAGS="--repack 0 -ngl 0 -nopo 1"

find_model() { [ -f "$1" ] && { echo "$1"; return; }; find $HOME/ail-scoreboard/models $HOME /mnt/e/AIL /mnt/e 2>/dev/null -maxdepth 4 -iname "$1" | head -1; }
MODELS="${MODELS_LIST:-smollm2:*smollm2-1.7b*q4_k_m*.gguf llama32:*llama-3.2-1b*q4_k_m*.gguf qwen15:qwen2.5-1.5b-instruct-q4_k_m.gguf}"

{
  echo "# Zen 3 prompt at 1 thread, $(hostname), $(date -u +%Y-%m-%dT%H%MZ)"
  echo; echo "CPU: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2). THP: $(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null)."
  echo "main = Ail-LLM $LLMC on AIL $PIN; roll = same on AIL $AILROLL. tok/s, 1 thread, best of 3 interleaved, scoreboard prompt."
  echo; echo "| model | main | roll | GEMM=0 | GLUE=0 | llama.cpp | main/llama | roll/llama |"; echo "|---|---:|---:|---:|---:|---:|---:|---:|"
} > "$OUT"
pp() { local b=$1 m=$2; shift 2; env "$@" AIL_HUGE_PAGES=1 AIL_THREADS=1 AIL_LLM_IGNORE_EOS=1 "$WORK/ail-llm-$b" "$m" --prompt-file "$PROMPT" -n 1 --act 8 --no-lookup 2>&1 | grep -o "prompt [0-9]* tok in [0-9]* ms ([0-9.]*" | grep -o "([0-9.]*" | tr -d '('; }
best() { printf "%s\n" "$@" | sort -g | tail -1; }
r2() { awk -v x="$1" -v y="$2" 'BEGIN{if(y>0) printf "%.2f", x/y}'; }
FIRSTM=""; : > "$WORK/types.txt"
for spec in $MODELS; do
  name=${spec%%:*}; M=$(find_model "${spec#*:}")
  [ -f "$M" ] || { say "no $name model (MODELS_LIST=name:/path ...)"; continue; }
  case "$M" in /mnt/*) cp -n "$M" "$WORK/" && M="$WORK/$(basename "$M")";; esac   # time from ext4, not drvfs
  [ -z "$FIRSTM" ] && FIRSTM="$M"
  # The file's tensor types (the PC files may not be the cloud's): name, bytes, types by tensor kind.
  { echo; echo "$name: $(basename "$M") $(stat -c %s "$M") bytes"; python3 -I "$HERE/gguf_types.py" "$M" 2>&1 | sed 's/^/    /'; } >> "$WORK/types.txt"
  NT=$(AIL_THREADS=1 "$WORK/ail-llm-main" "$M" --prompt-file "$PROMPT" -n 1 --act 8 --no-lookup 2>&1 | grep -o "prompt [0-9]* tok" | grep -o "[0-9]*")
  for b in main roll; do AIL_THREADS=4 "$WORK/ail-llm-$b" "$M" --prompt-file "$PROMPT" -n 2 --act 8 --no-lookup --logits "$WORK/lg-$b.bin" >/dev/null 2>>"$LOG"; done
  cmp -s "$WORK/lg-main.bin" "$WORK/lg-roll.bin" && say "$name: same logits" || say "$name: LOGITS DIFFER"
  A=(); R=(); G=(); U=(); L=()
  for r in 1 2 3; do
    A+=("$(pp main "$M")"); R+=("$(pp roll "$M")"); G+=("$(pp main "$M" AIL_CPU_GEMM=0)"); U+=("$(pp main "$M" AIL_LLM_CPU_GLUE=0)")
    L+=("$("$LB" -m "$M" -t 1 -p "${NT:-428}" -n 0 -r 1 $LFLAGS -o csv 2>>"$LOG" </dev/null | tail -1 | awk -F, '{gsub(/"/,""); print $(NF-1)}')")
  done
  say "$name ($NT tok) main ${A[*]} roll ${R[*]} gemm0 ${G[*]} glue0 ${U[*]} llama ${L[*]}"
  a=$(best "${A[@]}"); r=$(best "${R[@]}"); l=$(best "${L[@]}")
  echo "| $name | $a | $r | $(best "${G[@]}") | $(best "${U[@]}") | $l | $(r2 $a $l) | $(r2 $r $l) |" >> "$OUT"
done

# Profile (cpu-clock works without hardware counters in WSL2).
PERF=$(command -v perf || ls /usr/lib/linux-tools/*/perf 2>/dev/null | head -1)
if [ -n "$PERF" ] && [ -n "$FIRSTM" ]; then
  for b in main roll; do
    AIL_HUGE_PAGES=1 AIL_THREADS=1 AIL_LLM_IGNORE_EOS=1 "$PERF" record -e cpu-clock -F 2000 -o "$WORK/perf-$b.data" "$WORK/ail-llm-$b" "$FIRSTM" --prompt-file "$PROMPT" -n 1 --act 8 --no-lookup >/dev/null 2>>"$LOG"
    { echo; echo "## perf ($b, $(basename "$FIRSTM"), cpu-clock)"; echo '```'
      "$PERF" report -i "$WORK/perf-$b.data" --no-children --sort sym 2>/dev/null | grep -v '^#' | grep -v '^$' | head -15
      echo '```'; } >> "$OUT"
  done
  { echo; echo "## hottest lines of rt.vec_rq4k_a2 (main)"; echo '```'
    "$PERF" annotate -i "$WORK/perf-main.data" rt.vec_rq4k_a2 --stdio 2>/dev/null | awk '$1+0>0.5' | sort -rn | head -25
    echo '```'; } >> "$OUT"
else
  echo; echo "(no perf here)" >> "$OUT"
fi
{ echo; echo "## Tensor types of the files"; echo '```'; cat "$WORK/types.txt" 2>/dev/null; echo '```'; } >> "$OUT"
echo; cat "$OUT"
