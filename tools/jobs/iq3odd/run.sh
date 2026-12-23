#!/usr/bin/env bash
# iquants PC job iq3odd (2026-12-23): IQ3_S under --act 8 in three forms, one binary: unpacked to Q6_K (q6, today's form
# below 8 threads), unpacked to 144-byte blocks (q4, Ail-LLM PR 655 with AIL PR 3096), and in place (place, today's form
# from 8 threads). Prompt and decode at 1, 6, 8 and 12 threads, best of 3, interleaved, llama-bench beside, and each form's
# peak memory. It decides whether q4 replaces both (IQ3S_INPLACE_THREADS). The three give the same output (checked here).
#
#   bash run.sh     (run INSIDE WSL2 or Linux; installs nothing; JOBS is not used, there is one build)
set -u
AILBR=claude/q4k-odd-pin-1798012000; AILC=c45ab072883336db42504ea8b5b5e130c0c6d9c5
LLMBR=claude/iq3s-odd-1798002000; LLMC=bb9ba06bc26b0aedc17b02febbbacfd9880699e5
[ "$(uname -s)" = Linux ] || { echo "run this inside WSL2"; exit 1; }
WORK="${WORK:-$HOME/iq-pf2}"; mkdir -p "$WORK"; cd "$WORK" || exit 1
LOG="$WORK/iq3odd-log.txt"; OUT="$WORK/iq3odd-result.md"; : > "$LOG"
say() { echo "[iq3odd] $*" | tee -a "$LOG" >&2; }
HERE="$(cd "$(dirname "$0")" && pwd)"
BIN="${BIN:-$WORK/bin-iq3odd}"
if [ ! -x "$BIN" ]; then
  [ -d llm/.git ] || git clone -q https://github.com/kksimp/Ail-LLM.git llm || { say "clone Ail-LLM failed"; exit 1; }
  [ -d ail/.git ] || git clone -q https://github.com/kksimp/ail.git ail || { say "clone ail failed"; exit 1; }
  git -C llm fetch -q origin "$LLMBR" && git -C ail fetch -q origin "$AILBR" || { say "fetch failed"; exit 1; }
  [ -d ail-iq3odd ] || git -C ail worktree add -q --detach "$WORK/ail-iq3odd" "$AILC" || exit 1
  [ -d llm-iq3odd ] || git -C llm worktree add -q --detach "$WORK/llm-iq3odd" "$LLMC" || exit 1
  say "building"
  ( cd llm-iq3odd && AIL="$WORK/ail-iq3odd/ail" ./run.sh build ) > "$WORK/build-iq3odd.log" 2>&1
  cp llm-iq3odd/build/ail-llm "$BIN" || { say "build failed: $WORK/build-iq3odd.log"; tail -5 "$WORK/build-iq3odd.log"; exit 1; }
fi
LB="${LLAMA_BENCH:-$(ls -d "$HOME"/ail-scoreboard/llama.cpp/build-cpu*/bin/llama-bench 2>/dev/null | head -1)}"
model() {
  local m; m=$(find "$HOME/iq-sweep/models" "$HOME/ail-scoreboard/models" "$HOME/models" /mnt/e/AIL -maxdepth 3 -iname "$1" 2>/dev/null | head -1)
  case "$m" in /mnt/*) mkdir -p models; [ -f "models/$1" ] || cp "$m" "models/$1"; m="$WORK/models/$1";; esac
  echo "$m"
}
for i in $(seq 1 14); do echo "Page $i. The harbour town woke slowly, and the boats came in past the long wall with their lamps still lit against the fog."; done > "$WORK/p400.txt"
run() { # form threads -> "prompt decode peakMiB outputsum"
  case "$1" in q6) e="AIL_LLM_WIDEN=iq3s AIL_LLM_IQ3S=q6_k";; q4) e="AIL_LLM_WIDEN=iq3s";; place) e="AIL_LLM_WIDEN=0";; esac
  env $e AIL_HUGE_PAGES=1 AIL_THREADS="$2" AIL_LLM_IGNORE_EOS=1 "$BIN" "$M" --prompt-file "$WORK/p400.txt" -n 48 --act 8 --no-lookup \
    > "$WORK/iq3odd.o" 2> "$WORK/iq3odd.e" < /dev/null &
  local p=$! h=0 x
  while x=$(awk '/VmHWM/{print $2}' /proc/$p/status 2>/dev/null) && [ -n "$x" ]; do h=$x; sleep 0.1; done; wait $p
  cat "$WORK/iq3odd.o" "$WORK/iq3odd.e" >> "$LOG"
  echo "$(cat "$WORK/iq3odd.o" "$WORK/iq3odd.e" | grep -oE '[0-9]+ tok in [0-9]+ ms \([0-9.]+' | sed 's/.*(//' | head -2 | xargs) $((h / 1024)) $(grep -vE ' ms[ ,(]| ms$|MiB|MB|GB' "$WORK/iq3odd.o" | md5sum | cut -c1-8)"
}
lrun() { [ -x "$LB" ] || { echo "- -"; return; }; "$LB" -m "$M" -t "$1" -r 1 --repack 0 -o csv -p 400 -n 48 2>>"$LOG" </dev/null | tail -2 | awk -F, '{gsub(/"/,""); printf "%s ", $(NF-1)}'; }
col() { local c=$1; shift; printf "%s\n" "$@" | awk -v c="$c" '{print $c}' | grep -v '^-*$' | sort -g | tail -1; }
{
  echo "# IQ3_S forms under --act 8, $(hostname), $(date -u +%Y-%m-%dT%H%MZ)"
  echo; echo "tok/s, prompt of about 400 tokens then 48 tokens, best of 3, interleaved. Ail-LLM ${LLMC:0:8}, AIL ${AILC:0:8}."
  echo; echo "| file | thr | form | prompt | decode | peak MiB |"; echo "|---|---:|---|---:|---:|---:|"
} > "$OUT"
for f in ${FILES:-q-IQ3_S.gguf}; do
  M=$(model "$f"); [ -n "$M" ] || { say "no $f"; continue; }
  sums=""
  for t in ${THREADS:-1 6 8 12}; do
    Q6=(); Q4=(); PL=(); L=()
    for r in $(seq 1 "${ROUNDS:-3}"); do Q6+=("$(run q6 $t)"); Q4+=("$(run q4 $t)"); PL+=("$(run place $t)"); L+=("$(lrun $t)"); done
    say "$f t$t q6 $(printf '[%s] ' "${Q6[@]}")q4 $(printf '[%s] ' "${Q4[@]}")place $(printf '[%s] ' "${PL[@]}")llama $(printf '[%s] ' "${L[@]}")"
    sums="$sums $(printf '%s\n' "${Q6[@]}" "${Q4[@]}" "${PL[@]}" | awk '{print $4}' | sort -u | xargs)"
    echo "| $f | $t | q6 | $(col 1 "${Q6[@]}") | $(col 2 "${Q6[@]}") | $(col 3 "${Q6[@]}") |" >> "$OUT"
    echo "| $f | $t | q4 | $(col 1 "${Q4[@]}") | $(col 2 "${Q4[@]}") | $(col 3 "${Q4[@]}") |" >> "$OUT"
    echo "| $f | $t | place | $(col 1 "${PL[@]}") | $(col 2 "${PL[@]}") | $(col 3 "${PL[@]}") |" >> "$OUT"
    echo "| $f | $t | llama.cpp | $(col 1 "${L[@]}") | $(col 2 "${L[@]}") | |" >> "$OUT"
  done
  { echo; echo "$f output sums (one value = every run gave the same text): $(echo $sums | tr ' ' '\n' | sort -u | xargs)"; } >> "$LOG"
  say "$f output sums: $(echo $sums | tr ' ' '\n' | sort -u | xargs)"
done
{ echo; echo '```'; grep '^\[iq3odd\]' "$LOG"; echo '```'; } >> "$OUT"
cp "$OUT" "$HERE/result-$(hostname)-$(date -u +%Y-%m-%dT%H%MZ).md" 2>/dev/null
echo; cat "$OUT"
