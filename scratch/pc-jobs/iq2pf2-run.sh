#!/usr/bin/env bash
# iquants PC job iq2pf2 (2026-12-22), replaces iq2pf: IQ2_S decode (q-IQ2_M, all IQ2_S) trailed llama.cpp on Zen 3
# (0.86/0.80/0.73 at t1/6/12). Ail-LLM main f435463e on its pin AIL 9e15c9f5 (base: prefetcht0 1 KiB ahead) against three
# probes of the one-token kernel's prefetch on the same AIL, branch claude/iq2s-pf-probe-1797967415: d2048 (2 KiB ahead), nta (prefetchnta), none.
# Then q-IQ3_S at t6 and t12 on base, widened (default below 8 threads) against in place: whether the switch moves to 6.
#
#   bash run.sh     (run INSIDE WSL2 or Linux; installs nothing; needs ~15 GB free RAM for two builds at a time, or JOBS=1)
#
# Work dir ~/iq-pf2; models, prompt and llama-bench are found where the iqsweep job had them.
set -u
BR=claude/iq2s-pf-probe-1797967415
VARS="base:9e15c9f5b2ea2a023429b766a924b49acade22b3 d2048:b8ce9ec10825cf6096419533e6749c0460df2582 nta:5ceea37b3cd063cf1564ac6d1075894e5779b30d none:53043420b0cc77ab35a622ebb8bc14ea7881d079"
[ "$(uname -s)" = Linux ] || { echo "run this inside WSL2"; exit 1; }
WORK="${WORK:-$HOME/iq-pf2}"; mkdir -p "$WORK"; cd "$WORK"
LOG="$WORK/log.txt"; OUT="$WORK/result.md"; : > "$LOG"
say() { echo "[iq2pf2] $*" | tee -a "$LOG" >&2; }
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
PROMPT="$HOME/iq-sweep/prompt.txt"
[ -f "$PROMPT" ] || { PROMPT="$WORK/prompt.txt"; for i in $(seq 1 20); do echo "The harbour town woke slowly that autumn, and the fishing boats came in before dawn with crates of mackerel."; done > "$PROMPT"; }
LB="${LLAMA_BENCH:-$(ls -d "$HOME"/ail-scoreboard/llama.cpp/build-cpu*/bin/llama-bench 2>/dev/null | head -1)}"
model() {
  local m; m=$(find "$HOME/iq-sweep/models" "$HOME/ail-scoreboard/models" "$HOME/models" /mnt/e/AIL -maxdepth 3 -iname "$1" 2>/dev/null | head -1)
  case "$m" in /mnt/*) mkdir -p models; [ -f "models/$1" ] || cp "$m" "models/$1"; m="$WORK/models/$1";; esac
  echo "$m"
}
M=$(model q-IQ2_M.gguf); M3=$(model q-IQ3_S.gguf)
[ -n "$M" ] || { say "no q-IQ2_M.gguf"; exit 1; }
run() { # bin model threads widen -> "pp tg"
  AIL_LLM_WIDEN="$4" AIL_HUGE_PAGES=1 AIL_THREADS="$3" AIL_LLM_IGNORE_EOS=1 "$WORK/bin-$1" "$2" --prompt-file "$PROMPT" -n 65 --act 8 --no-lookup 2>&1 </dev/null |
    tee -a "$LOG" | awk '
    { if (match($0, /prompt [0-9]+ tok in [0-9]+ ms \([0-9.]+/)) { s = substr($0, RSTART, RLENGTH); sub(/.*\(/, "", s); pp = s }
      if (match($0, /generated [0-9]+ tok in [0-9]+ ms \([0-9.]+/)) { s = substr($0, RSTART, RLENGTH); sub(/.*\(/, "", s); tg = s } }
    END { print (pp == "" ? "-" : pp), (tg == "" ? "-" : tg) }'
}
lrun() { [ -x "$LB" ] || { echo -; return; }; "$LB" -m "$1" -t "$2" -r 1 --repack 0 -o csv -p 0 -n 64 2>>"$LOG" </dev/null | tail -1 | awk -F, '{gsub(/"/,""); print $(NF-1)}'; }
best() { printf "%s\n" "$@" | grep -v '^-*$' | sort -g | tail -1; }
{
  echo "# IQ2_S one-token prefetch probes, $(hostname), $(date -u +%Y-%m-%dT%H%MZ)"
  echo; echo "q-IQ2_M, --act 8 --no-lookup, decode tok/s, best of 3, interleaved. Ail-LLM $LLM, AIL 9e15c9f5 (base) and probes."
  echo; echo "| thr | base | d2048 | nta | none | llama |"; echo "|---:|---:|---:|---:|---:|---:|"
} > "$OUT"
declare -A G
for t in 1 6 12; do
  for k in base d2048 nta none llama; do G[$k]=""; done
  for r in 1 2 3; do
    for k in base d2048 nta none; do read -r p g < <(run $k "$M" $t ""); G[$k]="${G[$k]} $g"; done
    G[llama]="${G[llama]} $(lrun "$M" $t)"
  done
  say "t$t base${G[base]} | d2048${G[d2048]} | nta${G[nta]} | none${G[none]} | llama${G[llama]}"
  echo "| $t | $(best ${G[base]}) | $(best ${G[d2048]}) | $(best ${G[nta]}) | $(best ${G[none]}) | $(best ${G[llama]}) |" >> "$OUT"
done
if [ -n "$M3" ]; then
  { echo; echo "q-IQ3_S on base, best of 3"; echo; echo "| thr | pp widened | pp in place | tg widened | tg in place | tg llama |"; echo "|---:|---:|---:|---:|---:|---:|"; } >> "$OUT"
  for t in 6 12; do
    A=(); B=(); C=(); E=(); L=()
    for r in 1 2 3; do
      read -r p g < <(run base "$M3" $t iq3s); A+=("$p"); B+=("$g")
      read -r p g < <(run base "$M3" $t 0); C+=("$p"); E+=("$g")
      L+=("$(lrun "$M3" $t)")
    done
    say "IQ3_S t$t wide ${A[*]} / ${B[*]} | place ${C[*]} / ${E[*]} | llama ${L[*]}"
    echo "| $t | $(best "${A[@]}") | $(best "${C[@]}") | $(best "${B[@]}") | $(best "${E[@]}") | $(best "${L[@]}") |" >> "$OUT"
  done
fi
{ echo; echo '```'; grep '^\[iq2pf2\]' "$LOG"; echo '```'; } >> "$OUT"
cp "$OUT" "$HERE/result-$(hostname)-$(date -u +%Y-%m-%dT%H%MZ).md" 2>/dev/null
echo; cat "$OUT"
