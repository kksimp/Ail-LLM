#!/usr/bin/env bash
# iquants PC job iqone (2026-12-22; replaces iq2one): one-token decode of the I-quants trails llama.cpp on Zen 3 (0.73 to
# 0.95x). The lighter one-token loops of AIL PR 3031 and the PR stacked on it, on AIL 9e15c9f5 (new), against that AIL
# (base, reused from the iq2pf2 job's ~/iq-pf2 when it is there), Ail-LLM f435463e: seven formats at 1, 6 and 12 threads,
# best of 3, interleaved, llama-bench beside. IQ3_S twice: as the default runs it and kept in place (AIL_LLM_WIDEN=0), to
# see where the switch belongs. Output checked equal in the cloud.
#
#   bash run.sh     (run INSIDE WSL2 or Linux; installs nothing)
set -u
BR=claude/iq-one-probe-1797979335
VARS="base:9e15c9f5b2ea2a023429b766a924b49acade22b3 new:03530fbc6406d38756e097044b7d17352c9bf26b"
[ "$(uname -s)" = Linux ] || { echo "run this inside WSL2"; exit 1; }
WORK="${WORK:-$HOME/iq-pf2}"; mkdir -p "$WORK"; cd "$WORK"
LOG="$WORK/iqone-log.txt"; OUT="$WORK/iqone-result.md"; : > "$LOG"
say() { echo "[iqone] $*" | tee -a "$LOG" >&2; }
HERE="$(cd "$(dirname "$0")" && pwd)"
LLM=f435463e
[ -d llm/.git ] || git clone -q https://github.com/kksimp/Ail-LLM.git llm || { say "clone Ail-LLM failed"; exit 1; }
[ -d ail/.git ] || git clone -q https://github.com/kksimp/ail.git ail || { say "clone ail failed"; exit 1; }
git -C llm fetch -q origin; git -C ail fetch -q origin main "$BR"
build() { # name commit
  [ -x "$WORK/bin-$1" ] && return 0
  [ -d "ail-$1" ] || git -C ail worktree add -q --detach "$WORK/ail-$1" "$2" || return 1
  [ -d "llm-$1" ] || git -C llm worktree add -q --detach "$WORK/llm-$1" "$LLM" || return 1
  ( cd "llm-$1" && AIL="$WORK/ail-$1/ail" ./run.sh build ) > "$WORK/build-$1.log" 2>&1
  cp "llm-$1/build/ail-llm" "$WORK/bin-$1" 2>/dev/null
}
n=0
for v in $VARS; do
  say "building ${v%%:*}"; build "${v%%:*}" "${v#*:}" & n=$((n + 1))
  [ $((n % ${JOBS:-2})) = 0 ] && wait
done; wait
for v in $VARS; do [ -x "bin-${v%%:*}" ] || { say "build ${v%%:*} failed: $WORK/build-${v%%:*}.log"; tail -5 "build-${v%%:*}.log"; exit 1; }; done
LB="${LLAMA_BENCH:-$(ls -d "$HOME"/ail-scoreboard/llama.cpp/build-cpu*/bin/llama-bench 2>/dev/null | head -1)}"
model() {
  local m; m=$(find "$HOME/iq-sweep/models" "$HOME/ail-scoreboard/models" "$HOME/models" /mnt/e/AIL -maxdepth 3 -iname "$1" 2>/dev/null | head -1)
  case "$m" in /mnt/*) mkdir -p models; [ -f "models/$1" ] || cp "$m" "models/$1"; m="$WORK/models/$1";; esac
  echo "$m"
}
echo "The harbour town woke slowly" > "$WORK/p5.txt"
run() { # bin threads -> decode tok/s
  AIL_HUGE_PAGES=1 AIL_THREADS="$2" AIL_LLM_IGNORE_EOS=1 "$WORK/bin-$1" "$M" --prompt-file "$WORK/p5.txt" -n 48 --act 8 --no-lookup 2>&1 </dev/null |
    tee -a "$LOG" | grep -oE '[0-9]+ tok in [0-9]+ ms \([0-9.]+' | tail -1 | sed 's/.*(//'
}
lrun() { [ -x "$LB" ] || { echo -; return; }; "$LB" -m "$M" -t "$1" -r 1 --repack 0 -o csv -p 0 -n 48 2>>"$LOG" </dev/null | tail -1 | awk -F, '{gsub(/"/,""); print $(NF-1)}'; }
best() { printf "%s\n" "$@" | grep -v '^-*$' | sort -g | tail -1; }
{
  echo "# I-quant one-token kernels, $(hostname), $(date -u +%Y-%m-%dT%H%MZ)"
  echo; echo "--act 8, decode tok/s (48 tokens), best of 3, interleaved. Ail-LLM $LLM, AIL 9e15c9f5 (base) and $BR (new)."
  echo; echo "| file | thr | base | new | llama | new/llama |"; echo "|---|---:|---:|---:|---:|---:|"
} > "$OUT"
for f in ${FILES:-IQ2_M IQ3_S IQ3_S:0 IQ1_S IQ1_M IQ2_XXS IQ2_XS IQ3_XXS}; do
  M=$(model "q-${f%:0}.gguf"); [ -n "$M" ] || { say "no q-${f%:0}.gguf"; continue; }
  unset AIL_LLM_WIDEN; [ "$f" = "${f%:0}" ] || export AIL_LLM_WIDEN=0
  for t in ${THREADS:-1 6 12}; do
    A=(); B=(); L=()
    for r in 1 2 3; do A+=("$(run base $t)"); B+=("$(run new $t)"); L+=("$(lrun $t)"); done
    say "$f t$t base ${A[*]} | new ${B[*]} | llama ${L[*]}"
    a=$(best "${A[@]}"); b=$(best "${B[@]}"); l=$(best "${L[@]}")
    echo "| $f | $t | $a | $b | $l | $(awk "BEGIN { if ($l + 0 > 0) printf \"%.2f\", $b / $l }") |" >> "$OUT"
  done
done
{ echo; echo '```'; grep '^\[iqone\]' "$LOG"; echo '```'; } >> "$OUT"
cp "$OUT" "$HERE/result-$(hostname)-$(date -u +%Y-%m-%dT%H%MZ).md" 2>/dev/null
echo; cat "$OUT"
