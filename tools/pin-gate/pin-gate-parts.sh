#!/usr/bin/env bash
# Pin gate: Ail-LLM main (old AIL pin) against the pin branch, on the machine it runs on (ail-linux or the Mac).
# Works in its own folder; changes nothing else.  WORK=DIR MODELS=DIR bash pin-gate.sh ; the report is $WORK/report.md
# The whole gate in short, separate bookings. Same checks as pin-gate.sh, any gap between parts, same WORK and MODELS each time:
#   PART=pin      build the pin          PART=main     build main (finished builds are kept)
#   PART=tests    ail test, parcheck     PART=compare  text, logits, timings (one model: ONLY=NAME, part of the file name)
#   PART=check    tools/check.sh on the 1.5B Q4_K_M (not on the Mac)       PART=verdict  what has run, PASS or FAIL
set -u
MAIN=e73ea7edaa060879114e58fe4e63e0f085f939fd
PIN=05e2fdaf348ab395132a6c6eb50e592a76fcba33
WORK=${WORK:-$HOME/ail-llm-pin-e2f0}; MODELS=${MODELS:-$HOME/models}
mkdir -p "$WORK"; cd "$WORK" || exit 1
R=$WORK/report.md; T0=$SECONDS
case "${PART:-}" in pin|main|tests|compare|check|verdict) ;; *) echo "PART=pin|main|tests|compare|check|verdict" >&2; exit 2 ;; esac
say() { echo "$*" | tee -a "$R"; }
fin() { say "= $PART $1, $((SECONDS - T0)) s"; [ "$1" = ok ]; exit $?; }
say "# $PART, $(uname -sm), $(date -u +%FT%RZ), pin $PIN"
export AIL_HUGE_PAGES=1 AIL_THREADS=${AIL_THREADS:-4}
if [ "$PART" = verdict ]; then
  bad=
  for p in pin main tests compare $([ "$(uname -s)" = Darwin ] || echo check); do
    l=$(grep -E "^= $p (ok|FAILED)" "$R" | tail -1); case "$l" in "= $p ok"*) ;; *) bad="$bad $p" ;; esac
  done
  # compare may run once per model (ONLY=), so one failed run counts even if a later one passed.
  grep -q "^= compare FAILED" "$R" && bad="$bad compare-had-a-failure"
  [ -z "$bad" ] && { say "VERDICT: PASS"; exit 0; }
  say "VERDICT: FAIL or not run:$bad"; exit 1
fi
if [ "$PART" = pin ] || [ "$PART" = main ]; then
  v=$PART; [ "$v" = main ] && c=$MAIN || c=$PIN
  [ -d "$v/.git" ] || git clone -q https://github.com/kksimp/Ail-LLM "$v" || fin FAILED
  if [ "$(cat "built-$v" 2>/dev/null)" = "$c" ] && [ -x "$v/build/ail-llm" ]; then say "- $v already built"; fin ok; fi
  rm -f "built-$v"
  if ( cd "$v" && git fetch -q origin && git checkout -q --detach "$c" && rm -f build/ail-llm && ./run.sh build ) > "build-$v.log" 2>&1 && [ -x "$v/build/ail-llm" ]; then echo "$c" > "built-$v"; fin ok; fi
  tail -15 "build-$v.log" | tee -a "$R"; fin FAILED
fi
[ "$(cat built-pin 2>/dev/null)" = "$PIN" ] || { say "- run PART=pin first"; fin FAILED; }
if [ "$PART" = tests ]; then
  st=ok
  ( cd pin && .ail-src/ail test src/main.ail ) > test.log 2>&1; rc=$?
  say "- tests: $(grep -E '^[0-9]+ passed, [0-9]+ failed' test.log | tail -1), exit $rc"
  if [ $rc != 0 ]; then
    # A failure counts against the pin unless the same test fails on main too.
    st=FAILED
    grep -E '^FAIL ' test.log | awk '{print $2}' | sort -u > fail-pin.txt; sed 's/^/  pin fails: /' fail-pin.txt | tee -a "$R"
    n=$(sed -nE 's/^[0-9]+ passed, ([0-9]+) failed.*/\1/p' test.log | tail -1)
    if [ "$(cat built-main 2>/dev/null)" != "$MAIN" ]; then say "  (PART=main not built, so not compared with main)"
    elif [ -s fail-pin.txt ] && [ "$(wc -l < fail-pin.txt)" -eq "${n:-0}" ]; then
      ( cd main && .ail-src/ail test src/main.ail ) > test-main.log 2>&1
      say "- tests on main: $(grep -E '^[0-9]+ passed, [0-9]+ failed' test-main.log | tail -1)"
      grep -E '^FAIL ' test-main.log | awk '{print $2}' | sort -u > fail-main.txt; sed 's/^/  main fails: /' fail-main.txt | tee -a "$R"
      only=$(comm -23 fail-pin.txt fail-main.txt)
      [ -z "$only" ] && { st=ok; say "  every test the pin fails also fails on main"; } || say "  only the pin fails: $(echo $only)"
    fi
  fi
  ( cd pin && ./run.sh parcheck ) > parcheck.log 2>&1 || st=FAILED
  say "- parcheck: $(tail -1 parcheck.log)"
  fin $st
fi
if [ "$PART" = check ]; then
  f=$(ls "$MODELS"/*.gguf 2>/dev/null | grep -iE '1\.5b.*q4_k_m' | head -1)
  [ -n "$f" ] || { say "- no 1.5B Q4_K_M file in $MODELS"; fin FAILED; }
  st=ok; ( cd pin && tools/check.sh "$f" ) > check.log 2>&1 || st=FAILED
  say "- check.sh $(basename "$f"): $(tail -2 check.log | tr '\n' ' ')"; fin $st
fi
[ "$(cat built-main 2>/dev/null)" = "$MAIN" ] || { say "- run PART=main first"; fin FAILED; }
st=ok; seen=0
python3 -c "print(' '.join(['The history of the printing press began in the fifteenth century when movable type changed Europe.']*24))" > p.txt
for f in "$MODELS"/*.gguf; do
  [ -f "$f" ] || continue
  n=$(basename "$f"); case "$n" in *vocab*|*mmproj*) continue ;; esac
  case "$n" in *"${ONLY:-}"*) ;; *) continue ;; esac
  [ "$(wc -c < "$f")" -lt 3000000000 ] || { say "- $n skipped (over 3 GB)"; continue; }
  seen=$((seen + 1))
  for x in "--act 8" ""; do
    for v in main pin; do
      "$v/build/ail-llm" "$f" --prompt-file p.txt -n 16 $x --logits "L-$v.bin" > "o-$v.txt" 2> "e-$v.txt"; echo $? > "rc-$v"
    done
    t=DIFF; cmp -s o-main.txt o-pin.txt && t=same
    l=DIFF; cmp -s L-main.bin L-pin.bin && l=same
    say "- $n [$x] text $t, logits $l, exit $(cat rc-main)/$(cat rc-pin)"
    [ "$t$l$(cat rc-pin)" = samesame0 ] || { [ "$(cat rc-main)" != 0 ] && [ "$(cat rc-main)" = "$(cat rc-pin)" ] && say "  (fails the same way on main)"; } || st=FAILED
  done
  for r in 1 2 3; do for v in main pin; do
    "$v/build/ail-llm" "$f" --prompt-file p.txt -n 32 --act 8 --no-lookup 2>&1 >/dev/null | grep -E '^load|generated' | sed "s/^/  $n $v: /" | tee -a "$R"
  done; done
done
rm -f L-main.bin L-pin.bin
[ "$seen" -gt 0 ] || { say "- no model compared"; st=FAILED; }
fin $st
