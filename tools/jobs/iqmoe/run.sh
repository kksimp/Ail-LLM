#!/usr/bin/env bash
# iquants PC job iqmoe (2026-12-23): prompts of a mixture with I-quant experts (Granite 3.1 1B A400M, IQ3_XS and IQ2_XXS)
# at 1, 6 and 12 threads, --act 8, best of 3, interleaved with llama-bench from the same minutes. Rows:
#   main   Ail-LLM main before PR 663
#   new    PR 663 (experts take 16 tokens at a time, passes of 256 tokens)
#   p512   PR 663 with the old pass length (AIL_LLM_MOE_PASS=512): does the shorter pass cost at 12 threads?
#   long   the branch after it (32 tokens a call)
# Checks that all four print the same text. Everything lives in /mnt/e/AIL/iq-moe; the models are copied to /dev/shm for the
# timing (about 1 GB) and removed again.
#
#   bash run.sh     (run INSIDE WSL2 or Linux; installs nothing; JOBS=1 builds one at a time)
set -u
AILC=9e15c9f5b2ea2a023429b766a924b49acade22b3
VARS="main:13409ca new:fdf71b1355a1b2be9cd5842a269e22ab8cae05f5 long:aa22f484c4f4a5c605c15b3a13cf84263a0957c3"
BRS="main claude/iq-moe-prompt-1798012800 claude/moe-long-runs-1798030000"
[ "$(uname -s)" = Linux ] || { echo "run this inside WSL2"; exit 1; }
WORK="${WORK:-/mnt/e/AIL/iq-moe}"; mkdir -p "$WORK/models" && cd "$WORK" || exit 1
LOG="$WORK/log.txt"; OUT="$WORK/result.md"; : > "$LOG"
say() { echo "[iqmoe] $*" | tee -a "$LOG" >&2; }
HERE="$(cd "$(dirname "$0")" && pwd)"
RAM=/dev/shm/iq-moe; mkdir -p "$RAM"; trap 'rm -rf /dev/shm/iq-moe' EXIT
export TMPDIR="$RAM"

need=0; for v in $VARS; do [ -x "bin-${v%%:*}" ] || need=1; done
if [ $need = 1 ]; then
  [ -d llm/.git ] || git clone -q https://github.com/kksimp/Ail-LLM.git llm || { say "clone Ail-LLM failed"; exit 1; }
  # shellcheck disable=SC2086
  git -C llm fetch -q origin $BRS || { say "fetch failed"; exit 1; }
  AIL="$HOME/iq-pf2/ail-base/ail"     # the same AIL commit, built by the earlier I-quant jobs
  if [ "$(git -C "$HOME/iq-pf2/ail-base" rev-parse HEAD 2>/dev/null)" != "$AILC" ]; then
    [ -d ail/.git ] || git clone -q https://github.com/kksimp/ail.git ail || { say "clone ail failed"; exit 1; }
    git -C ail checkout -q --detach "$AILC" || { say "no AIL $AILC"; exit 1; }
    AIL="$WORK/ail/ail"
  fi
  build() { # name commit
    [ -x "bin-$1" ] && return 0
    [ -d "llm-$1" ] || git -C llm worktree add -q --detach "$WORK/llm-$1" "$2" || return 1
    ( cd "llm-$1" && AIL="$AIL" ./run.sh build ) > "build-$1.log" 2>&1
    cp "llm-$1/build/ail-llm" "bin-$1"
  }
  for v in $VARS; do say "building ${v%%:*}"; build "${v%%:*}" "${v#*:}" || { say "build ${v%%:*} failed"; tail -5 "build-${v%%:*}.log"; exit 1; }; done
fi

LB="${LLAMA_BENCH:-$(ls -d "$HOME"/ail-scoreboard/llama.cpp/build-cpu*/bin/llama-bench 2>/dev/null | head -1)}"
[ -x "$LB" ] || { say "no llama-bench"; exit 1; }
LBIN="$(dirname "$LB")"
find_model() { find "$WORK/models" "$HOME/ail-scoreboard/models" "$HOME/iq-sweep/models" "$HOME/models" /mnt/e/AIL/models -maxdepth 3 -iname "$1" 2>/dev/null | head -1; }
model() { # type -> path; made from the Q4_K_M file when it is not there
  local m src; m=$(find_model "granite*1b*a400m*$1.gguf"); [ -n "$m" ] && { echo "$m"; return; }
  src=$(find_model "granite*1b*a400m*Q4_K_M.gguf")
  [ -n "$src" ] || { say "no Granite 1B A400M file: need the $1 or the Q4_K_M one in /mnt/e/AIL/models"; return; }
  [ -x "$LBIN/llama-quantize" ] && [ -x "$LBIN/llama-imatrix" ] || cmake --build "$(dirname "$LBIN")" --target llama-quantize llama-imatrix -j 6 >> "$LOG" 2>&1
  if [ ! -s models/imatrix.gguf ]; then
    for i in $(seq 1 200); do echo "Line $i. On day $((i * 7 % 31)) the $((i * 13 % 97)) boats came in past wall $((i * 5 % 11)), and somebody wrote down the names of all of them."; done > models/calib.txt
    "$LBIN/llama-imatrix" -m "$src" -f models/calib.txt -o models/imatrix.gguf -c 512 -t 6 >> "$LOG" 2>&1
  fi
  "$LBIN/llama-quantize" --allow-requantize --imatrix models/imatrix.gguf "$src" "models/granite-1b-a400m-$1.gguf" "$1" 6 >> "$LOG" 2>&1 || { say "quantize $1 failed"; return; }
  echo "$WORK/models/granite-1b-a400m-$1.gguf"
}
for i in $(seq 1 18); do echo "Page $i. The harbour town woke slowly, and the boats came in past the long wall with their lamps still lit against the fog."; done > "$WORK/p500.txt"
run() { # row threads -> "prompt decode peakMiB outputsum"
  local b=$1 e=X=1 p h=0 x; [ "$1" = p512 ] && { b=new; e=AIL_LLM_MOE_PASS=512; }
  env $e AIL_HUGE_PAGES=1 AIL_THREADS="$2" AIL_LLM_IGNORE_EOS=1 "$WORK/bin-$b" "$M" --prompt-file "$WORK/p500.txt" -n 32 --act 8 --no-lookup \
    > "$RAM/o" 2> "$RAM/e" < /dev/null &
  p=$!
  while x=$(awk '/VmHWM/{print $2}' /proc/$p/status 2>/dev/null) && [ -n "$x" ]; do h=$x; sleep 0.05; done; wait $p
  cat "$RAM/o" "$RAM/e" >> "$LOG"
  echo "$(cat "$RAM/o" "$RAM/e" | grep -aoE '[0-9]+ tok in [0-9]+ ms \([0-9.]+' | sed 's/.*(//' | head -2 | xargs) $((h / 1024)) $(grep -a '^ids ' "$RAM/e" "$RAM/o" | sed 's/.*ids //' | md5sum | cut -c1-8)"
}
col() { local c=$1; shift; printf "%s\n" "$@" | awk -v c="$c" '{print $c}' | sort -g | tail -1; }
{
  echo "# Mixture with I-quant experts, prompts, $(hostname), $(date -u +%Y-%m-%dT%H%MZ)"
  echo; echo "tok/s, best of 3, interleaved, --act 8, a prompt of about 500 tokens, then 32 tokens. $VARS. AIL ${AILC:0:8}. $("$LBIN/llama-cli" --version 2>&1 | grep -a version | head -1)"
  echo; echo "| file | thr | main | new | p512 | long | llama | new/llama | long/llama |"; echo "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
} > "$OUT"
for f in ${FILES:-IQ3_XS IQ2_XXS}; do
  S=$(model "$f"); [ -n "$S" ] || continue
  M="$RAM/$f.gguf"; cp "$S" "$M"
  N=$("$WORK/bin-new" "$M" --prompt-file "$WORK/p500.txt" -n 1 --act 8 2>&1 | grep -aoE 'prompt [0-9]+ tok' | grep -oE '[0-9]+')
  sums=""; peaks=""
  for t in ${THREADS:-1 6 12}; do
    A=(); B=(); C=(); D=(); L=()
    for _ in $(seq 1 "${ROUNDS:-3}"); do
      A+=("$(run main $t)"); B+=("$(run new $t)"); C+=("$(run p512 $t)"); D+=("$(run long $t)")
      L+=("$("$LB" -m "$M" -t "$t" -r 1 --repack 0 -o csv -p "$N" -n 0 2>>"$LOG" </dev/null | tail -1 | awk -F, '{gsub(/"/,""); print $(NF-1)}')")
    done
    say "$f t$t prompt $N tok: main $(printf '[%s] ' "${A[@]}")new $(printf '[%s] ' "${B[@]}")p512 $(printf '[%s] ' "${C[@]}")long $(printf '[%s] ' "${D[@]}")llama ${L[*]}"
    sums="$sums $(printf '%s\n' "${A[@]}" "${B[@]}" "${C[@]}" "${D[@]}" | awk '{print $4}' | sort -u | xargs)"
    a=$(col 1 "${A[@]}"); b=$(col 1 "${B[@]}"); c=$(col 1 "${C[@]}"); d=$(col 1 "${D[@]}"); l=$(col 1 "${L[@]}")
    echo "| $f | $t | $a | $b | $c | $d | $l | $(awk "BEGIN { if ($l + 0 > 0) printf \"%.2f\", $b / $l }") | $(awk "BEGIN { if ($l + 0 > 0) printf \"%.2f\", $d / $l }") |" >> "$OUT"
  done
  say "$f output sums (one value = the same text everywhere): $(echo $sums | tr ' ' '\n' | sort -u | xargs)"
  rm -f "$M"
done
{ echo; echo '```'; echo "each run: prompt tok/s, decode tok/s, peak MiB, output sum"; grep '^\[iqmoe\]' "$LOG"; echo '```'; } >> "$OUT"
cp "$OUT" "$HERE/result-$(hostname)-$(date -u +%Y-%m-%dT%H%MZ).md" 2>/dev/null
echo; cat "$OUT"
