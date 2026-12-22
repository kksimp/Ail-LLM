#!/usr/bin/env bash
# iquants PC job iq4xor (2026-12-22): IQ4_XS prompts trail llama.cpp on Zen 3 (0.88-0.99x). AIL branch
# claude/iq4xs-xor-1797968776 makes the sign by vpxor instead of vpsignb (which shares a port with the multiplies). Ail-LLM
# f435463e on AIL 9e15c9f5 (base, reused from the iq2pf2 job's ~/iq-pf2 when it is there) against that branch: q-IQ4_XS
# prompts at 1, 6 and 12 threads, best of 4, interleaved, llama-bench beside. Output checked equal in the cloud.
#
#   bash run.sh     (run INSIDE WSL2 or Linux; installs nothing)
set -u
BR=claude/iq4xs-xor-1797968776
VARS="base:9e15c9f5b2ea2a023429b766a924b49acade22b3 xor:005873d64fcebd2d77e571ddc7eda071df83b21a"
[ "$(uname -s)" = Linux ] || { echo "run this inside WSL2"; exit 1; }
WORK="${WORK:-$HOME/iq-pf2}"; mkdir -p "$WORK"; cd "$WORK"
LOG="$WORK/iq4xor-log.txt"; OUT="$WORK/iq4xor-result.md"; : > "$LOG"
say() { echo "[iq4xor] $*" | tee -a "$LOG" >&2; }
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
M=$(model q-IQ4_XS.gguf)
[ -n "$M" ] || { say "no q-IQ4_XS.gguf"; exit 1; }
run() { # bin threads -> "tokens pp"
  AIL_HUGE_PAGES=1 AIL_THREADS="$2" AIL_LLM_IGNORE_EOS=1 "$WORK/bin-$1" "$M" --prompt-file "$PROMPT" -n 2 --act 8 --no-lookup 2>&1 </dev/null |
    tee -a "$LOG" | awk '{ if (match($0, /prompt [0-9]+ tok in [0-9]+ ms \([0-9.]+/)) { s = substr($0, RSTART, RLENGTH); split(s, w, " "); n = w[2]; sub(/.*\(/, "", s); pp = s } } END { print (n == "" ? 400 : n), (pp == "" ? "-" : pp) }'
}
lrun() { [ -x "$LB" ] || { echo -; return; }; "$LB" -m "$M" -t "$1" -r 1 --repack 0 -o csv -p "$2" -n 0 2>>"$LOG" </dev/null | tail -1 | awk -F, '{gsub(/"/,""); print $(NF-1)}'; }
best() { printf "%s\n" "$@" | grep -v '^-*$' | sort -g | tail -1; }
{
  echo "# IQ4_XS prompt, mask instead of vpsignb, $(hostname), $(date -u +%Y-%m-%dT%H%MZ)"
  echo; echo "q-IQ4_XS, --act 8, prompt tok/s, best of 4, interleaved. Ail-LLM $LLM, AIL 9e15c9f5 (base) and $BR."
  echo; echo "| thr | base | xor | llama |"; echo "|---:|---:|---:|---:|"
} > "$OUT"
for t in 1 6 12; do
  A=(); B=(); L=()
  for r in 1 2 3 4; do
    read -r n p < <(run base $t); A+=("$p")
    read -r n p < <(run xor $t); B+=("$p")
    L+=("$(lrun $t "$n")")
  done
  say "t$t base ${A[*]} | xor ${B[*]} | llama ${L[*]}"
  echo "| $t | $(best "${A[@]}") | $(best "${B[@]}") | $(best "${L[@]}") |" >> "$OUT"
done
{ echo; echo '```'; grep '^\[iq4xor\]' "$LOG"; echo '```'; } >> "$OUT"
cp "$OUT" "$HERE/result-$(hostname)-$(date -u +%Y-%m-%dT%H%MZ).md" 2>/dev/null
echo; cat "$OUT"
