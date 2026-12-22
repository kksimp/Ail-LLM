#!/usr/bin/env bash
# Pin gate: Ail-LLM main (old AIL pin) against the pin branch, on the machine it runs on (ail-linux or the Mac).
# Works in its own folder; changes nothing else.  WORK=DIR MODELS=DIR bash pin-gate.sh ; the report is $WORK/report.md
# BUILD_ONLY=1: the builds, tests and parcheck, then stop.  SKIP_BUILD=1: only the comparisons and timings, after a BUILD_ONLY run.
set -u
MAIN=e73ea7edaa060879114e58fe4e63e0f085f939fd
PIN=05e2fdaf348ab395132a6c6eb50e592a76fcba33
WORK=${WORK:-$HOME/ail-llm-pin-e2f0}; MODELS=${MODELS:-$HOME/models}
mkdir -p "$WORK"; cd "$WORK" || exit 1
R=$WORK/report.md; [ -n "${SKIP_BUILD:-}" ] && [ -f "$R" ] || : > "$R"
echo "# pin gate $(uname -sm) $(date -u +%FT%RZ)${BUILD_ONLY:+ (build part)}${SKIP_BUILD:+ (timing part)}" >> "$R"
say() { echo "$*" | tee -a "$R"; }
export AIL_HUGE_PAGES=1 AIL_THREADS=${AIL_THREADS:-4}
if [ -z "${SKIP_BUILD:-}" ]; then
for v in main pin; do
  [ "$v" = main ] && c=$MAIN || c=$PIN
  [ -d "$v/.git" ] || git clone -q https://github.com/kksimp/Ail-LLM "$v" || { say "$v: clone FAILED"; exit 1; }
  ( cd "$v" && git fetch -q origin && git checkout -q --detach "$c" && rm -f build/ail-llm && ./run.sh build > "../build-$v.log" 2>&1 )
  if [ -x "$v/build/ail-llm" ]; then say "- build $v $c ok"; else say "- build $v FAILED"; tail -15 "build-$v.log" | tee -a "$R"; exit 1; fi
done
cd "$WORK/pin"
say "- tests: $(.ail-src/ail test src/main.ail 2>&1 | tee ../test.log | tail -2 | tr '\n' ' ') (test.log)"
if ./run.sh parcheck > ../parcheck.log 2>&1; then say "- parcheck clean"; else say "- parcheck FAILED: $(tail -3 ../parcheck.log | tr '\n' ' ')"; fi
cd "$WORK"
fi
if [ -n "${BUILD_ONLY:-}" ]; then say "BUILD PART DONE"; exit 0; fi
for v in main pin; do [ -x "$v/build/ail-llm" ] || { say "- $v/build/ail-llm missing: run the build part first"; exit 1; }; done
python3 -c "print(' '.join(['The history of the printing press began in the fifteenth century when movable type changed Europe.']*24))" > p.txt
first=
for f in "$MODELS"/*.gguf; do
  [ -f "$f" ] || continue
  n=$(basename "$f"); case "$n" in *vocab*|*mmproj*) continue ;; esac
  [ "$(wc -c < "$f")" -lt 3000000000 ] || { say "- $n skipped (over 3 GB)"; continue; }
  case "$n" in *1.5[Bb]*[Qq]4_[Kk]_[Mm]*) first=$f ;; esac
  for x in "--act 8" ""; do
    for v in main pin; do
      "$v/build/ail-llm" "$f" --prompt-file p.txt -n 16 $x --logits "L-$v.bin" > "o-$v.txt" 2> "e-$v.txt"; echo $? > "rc-$v"
    done
    t=DIFF; cmp -s o-main.txt o-pin.txt && t=same
    l=DIFF; cmp -s L-main.bin L-pin.bin && l=same
    say "- $n [$x] text $t, logits $l, exit $(cat rc-main)/$(cat rc-pin)"
  done
  for r in 1 2 3; do for v in main pin; do
    "$v/build/ail-llm" "$f" --prompt-file p.txt -n 32 --act 8 --no-lookup 2>&1 >/dev/null | grep -E '^load|generated' | sed "s/^/  $n $v: /" | tee -a "$R"
  done; done
done
rm -f L-main.bin L-pin.bin
if [ "$(uname -s)" = Darwin ]; then say "- check.sh: not run on the Mac (standing rule)"
elif [ -n "$first" ]; then say "- check.sh $(basename "$first"): $(cd pin && tools/check.sh "$first" 2>&1 | tee ../check.log | tail -2 | tr '\n' ' ')"; else say "- check.sh: no 1.5B Q4_K_M file here, NOT RUN"; fi
say "DONE"
