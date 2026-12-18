#!/usr/bin/env bash
# Peak memory: ail-llm (before the mem lane's PRs and now) against llama.cpp, on this Mac.
#   bash run.sh [NEW_COMMIT] [OLD_COMMIT]   (defaults: origin/main and 5b9ca0a, main before PRs 421/422)
# Reuses ~/ail-scoreboard (the scoreboard job's Ail-LLM clone, llama.cpp checkout and models):
# builds the two Ail-LLM commits into $WORK/mem/, llama-completion (CPU only) beside its llama-bench,
# waits for a quiet machine (load under 3, no AIL gate), then runs each model 3 times interleaved:
# 428-token prompt + 64 tokens, 4 threads, --act 8, llama-completion -c 512.
# Peak RSS from /usr/bin/time -l. Writes $WORK/results/mem-<host>-<date>.md and prints it.
set -u
NEW="${1:-origin/main}"; OLD="${2:-5b9ca0a}"
WORK="${WORK:-$HOME/ail-scoreboard}"; R="${REPS:-3}"; T="${THREADS:-4}"
STAMP="$(date -u +%Y-%m-%dT%H%MZ)"; HOST="$(hostname -s)"
OUT="$WORK/results/mem-$HOST-$STAMP.md"; LOG="$WORK/logs/mem-$STAMP.log"
mkdir -p "$WORK/mem" "$WORK/results" "$WORK/logs"
say() { echo "[mem] $*" | tee -a "$LOG" >&2; }
busy() { l=$(sysctl -n vm.loadavg | awk '{print $2}'); awk -v l="$l" 'BEGIN{exit !(l >= 3)}' && return 0; pgrep -f 'mac-gate\.sh|gate/fanout\.sh|ail selftest|self-host/run' >/dev/null; }
quiet() { w=0; while busy; do [ $w -ge 10800 ] && return 1; sleep 30; w=$((w+30)); done; }
D="$WORK/Ail-LLM"
[ -d "$D/.git" ] || git clone -q https://github.com/kksimp/Ail-LLM.git "$D"
( cd "$D" && git fetch -q origin ) || { say "fetch failed"; exit 1; }
for c in "$OLD" "$NEW"; do
  sha=$(cd "$D" && git rev-parse --short "$c") || { say "no commit $c"; exit 1; }
  [ -x "$WORK/mem/ail-llm-$sha" ] && continue
  say "building Ail-LLM $sha"
  ( cd "$D" && git checkout -q --detach "$sha" && rm -f build/ail-llm && ./run.sh build ) >>"$LOG" 2>&1 </dev/null
  [ -x "$D/build/ail-llm" ] || { say "build failed (log $LOG)"; exit 1; }
  cp "$D/build/ail-llm" "$WORK/mem/ail-llm-$sha"
done
OS=$(cd "$D" && git rev-parse --short "$OLD"); NS=$(cd "$D" && git rev-parse --short "$NEW")
LC=$(ls "$WORK"/llama.cpp/build-cpu-*/bin/llama-completion 2>/dev/null | head -1)
if [ -z "$LC" ]; then
  b=$(ls -d "$WORK"/llama.cpp/build-cpu-* 2>/dev/null | head -1)
  [ -n "$b" ] && ( cd "$WORK/llama.cpp" && cmake --build "$b" --target llama-completion -j ) >>"$LOG" 2>&1
  LC=$(ls "$WORK"/llama.cpp/build-cpu-*/bin/llama-completion 2>/dev/null | head -1)
fi
[ -n "$LC" ] || say "no llama-completion: llama.cpp column left out"
# The scoreboard's prompt (the harbour text, ~425 tokens).
P="$WORK/prompt.txt"
[ -s "$P" ] || { say "no $P: run the scoreboard job once first"; exit 1; }
rss() { /usr/bin/time -l "$@" >/dev/null 2>"$WORK/mem/t.err" </dev/null; awk '/maximum resident set size/{printf "%d", $1/1048576}' "$WORK/mem/t.err"; }
ROWS=""
for f in $(ls "$WORK"/models/*.gguf 2>/dev/null); do
  n=$(basename "$f" .gguf); mb=$(( $(stat -f %z "$f") / 1048576 ))
  [ $mb -gt 3500 ] && { say "skip $n (${mb} MiB)"; continue; }
  quiet || { say "busy, stopping"; break; }
  say "$n"
  o=""; nw=""; ll=""
  for r in $(seq $R); do
    o="$o $(AIL_THREADS=$T AIL_LLM_IGNORE_EOS=1 rss "$WORK/mem/ail-llm-$OS" "$f" --prompt-file "$P" -n 65 --act 8)"
    nw="$nw $(AIL_THREADS=$T AIL_LLM_IGNORE_EOS=1 rss "$WORK/mem/ail-llm-$NS" "$f" --prompt-file "$P" -n 65 --act 8)"
    [ -n "$LC" ] && ll="$ll $(rss "$LC" -m "$f" -f "$P" -n 64 -c 512 -t $T --no-warmup -no-cnv --ignore-eos)"
  done
  mn() { echo $* | tr ' ' '\n' | grep . | sort -n | head -1; }
  a=$(mn $o); b=$(mn $nw); c=$(mn $ll)
  ratio=$( [ -n "$c" ] && awk -v b="$b" -v c="$c" 'BEGIN{printf "%.2f", b/c}')
  ROWS="$ROWS| $n | $mb | $a | $b | ${c:--} | ${ratio:--} |
"
done
{ echo "# Peak memory on $HOST, $STAMP"; echo
  echo "Ail-LLM $OS (before) and $NS (now), --act 8, $T threads, the scoreboard's prompt + 64 tokens; llama-completion -c 512. Peak RSS MiB, best of $R (/usr/bin/time -l)."; echo
  echo "| model | file MiB | ail before | ail now | llama.cpp | now / llama |"; echo "|---|---|---|---|---|---|"; printf "%s" "$ROWS"; } > "$OUT"
cat "$OUT"
