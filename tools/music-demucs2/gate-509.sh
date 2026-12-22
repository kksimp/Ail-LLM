#!/usr/bin/env bash
# Gate for Ail-LLM PR 509 (Demucs products on mm32_panels) on ail-linux, after pin-gate-parts.sh PART=pin and PART=tests, in the same
# WORK. Works in $WORK only. Separate bookings, any gap between them (minutes are estimates):
#   PART=build     build 509 (4 cores, 7500 MB, 20 min)
#   PART=tests     all tests; a failure counts unless the same test fails on 545 too (4 cores, 7500 MB, 20 min)
#   PART=parcheck  4 cores, 7500 MB, 10 min
#   PART=compare   the same synthetic 20 s song through 545 and 509, three runs each: stems must agree to 90 dB (4 cores, 2500 MB, 10 min)
#   PART=verdict   GATE GREEN or GATE RED
# WORK=DIR PART=build bash gate-509.sh ; report: $WORK/report-509.md
set -uo pipefail
PIN=05e2fdaf348ab395132a6c6eb50e592a76fcba33; NEW=d8b0b96c6eb9cf8ac407cda8993e9926078c1b1f
WHASH=d9fa14133cfcc034a6758923bb3a8ca9f8dfd0b582134643bbf83f72c17576dd
case "${PART:-}" in build|tests|parcheck|compare|verdict) ;; *) echo "PART=build|tests|parcheck|compare|verdict" >&2; exit 2 ;; esac
WORK=${WORK:-$HOME/ail-llm-pin-e2f0}; mkdir -p "$WORK"; cd "$WORK" || exit 1
R=$WORK/report-509.md; T0=$SECONDS; st=ok
say() { echo "$*" | tee -a "$R"; }
fin() { say "= $PART $1 ${NEW:0:7}, $((SECONDS - T0)) s"; [ "$1" = ok ]; exit $?; }
need() { [ "$(cat "built-$1" 2>/dev/null)" = "$2" ] && [ -x "$1/build/ail-llm" ] || { say "- $1 is not built at $2; build it first"; fin FAILED; }; }
fails() { grep -E '^FAIL ' "$1" | awk '{print $2}' | sort -u; }
count() { grep -E '^[0-9]+ passed, [0-9]+ failed' "$1" | tail -1; }
say "# PR 509 $PART, $(uname -sm), $(date -u +%FT%RZ), $NEW on $PIN"
export AIL_HUGE_PAGES=1 AIL_THREADS=${AIL_THREADS:-4}
if [ "$PART" = verdict ]; then
  bad=
  for p in build tests parcheck compare; do
    case "$(grep -E "^= $p (ok|FAILED) ${NEW:0:7}," "$R" | tail -1)" in "= $p ok"*) ;; *) bad="$bad $p" ;; esac
  done
  [ -z "$bad" ] && { say "GATE GREEN"; exit 0; }
  say "GATE RED, failed or not run:$bad"; exit 1
fi
if [ "$PART" = build ]; then
  if [ "$(cat built-dm509 2>/dev/null)" = "$NEW" ] && [ -x dm509/build/ail-llm ]; then say "- already built"; fin ok; fi
  rm -f built-dm509
  [ -d dm509/.git ] || git clone -q https://github.com/kksimp/Ail-LLM dm509 || fin FAILED
  if ( cd dm509 && git fetch -q origin "$NEW" && git checkout -q --detach "$NEW" && rm -f build/ail-llm && ./run.sh build ) > build-dm509.log 2>&1 && [ -x dm509/build/ail-llm ]; then echo "$NEW" > built-dm509; fin ok; fi
  tail -15 build-dm509.log | tee -a "$R"; fin FAILED
fi
need dm509 "$NEW"
if [ "$PART" = tests ]; then
  ( cd dm509 && .ail-src/ail test src/main.ail ) > test-509.log 2>&1; rc=$?
  say "- tests: $(count test-509.log), exit $rc"
  [ $rc = 0 ] && fin ok
  fails test-509.log > fail-509.txt; sed 's/^/  509 fails: /' fail-509.txt | tee -a "$R"
  n=$(count test-509.log | sed -E 's/.* ([0-9]+) failed.*/\1/')
  # A crash or a failure without a name can't be compared, so it counts.
  [ -s fail-509.txt ] && [ "$(wc -l < fail-509.txt)" -eq "${n:-0}" ] || { say "  not every failure has a name in test-509.log"; tail -5 test-509.log | tee -a "$R"; fin FAILED; }
  need pin "$PIN"
  if [ -z "$(count test.log 2>/dev/null)" ]; then say "  no finished test.log from 545, running its tests"; ( cd pin && .ail-src/ail test src/main.ail ) > test.log 2>&1; fi
  say "- tests on 545: $(count test.log)"
  fails test.log > fail-545.txt
  only=$(comm -23 fail-509.txt fail-545.txt)
  [ -z "$only" ] && { say "  every test 509 fails also fails on 545"; fin ok; }
  say "  only 509 fails: $(echo $only)"; fin FAILED
fi
if [ "$PART" = parcheck ]; then
  ( cd dm509 && ./run.sh parcheck ) > parcheck-509.log 2>&1 || st=FAILED
  say "- parcheck: $(tail -1 parcheck-509.log)"; fin $st
fi
need pin "$PIN"
w=$WORK/htdemucs-955717e8.safetensors
if [ "$(sha256sum "$w" 2>/dev/null | cut -c1-64)" != "$WHASH" ]; then
  curl -sSfL -o "$w" https://huggingface.co/adefossez/HTDemucs/resolve/main/955717e8.safetensors || { say "- weights download failed"; fin FAILED; }
  [ "$(sha256sum "$w" | cut -c1-64)" = "$WHASH" ] || { say "- weights hash differs"; fin FAILED; }
fi
python3 - <<'PY'
import array, math, random, wave
random.seed(1); sr = 44100; x = array.array("h")
for i in range(20 * sr):
    t = i / sr; b = t % 0.5
    s = 0.25 * math.sin(2 * math.pi * 55 * t) + 0.12 * math.sin(2 * math.pi * 440 * t) + 0.1 * math.sin(2 * math.pi * 660 * t + 3 * math.sin(35 * t))
    s += 0.4 * math.exp(-14 * b) * math.sin(2 * math.pi * 60 * b) + 0.15 * math.exp(-40 * ((t + 0.25) % 0.5)) * random.uniform(-1, 1)
    x.append(int(20000 * s)); x.append(int(18000 * s))
w = wave.open("s20.wav", "wb"); w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr); w.writeframes(x.tobytes()); w.close()
PY
for r in 1 2 3; do for v in pin dm509; do
  rm -f "$v.raw"; "$v/build/ail-llm" demucs "$w" s20.wav --raw "$v.raw" -o "stems-$v" > "dm-$v.txt" 2>&1 || { say "- demucs $v failed: $(tail -1 "dm-$v.txt")"; st=FAILED; }
  say "  $v: $(tail -1 "dm-$v.txt")"
done; done
if python3 - <<'PY' | tee -a "$R"; then :; else st=FAILED; fi
import array, math, sys
def rd(p):
    a = array.array("f"); a.frombytes(open(p, "rb").read()); return a
a, b = rd("dm509.raw"), rd("pin.raw"); ok = len(a) == len(b) and len(a) > 0; n = len(b) // 4
for k, s in enumerate(("drums", "bass", "other", "vocals")):
    p, q = a[k * n:(k + 1) * n], b[k * n:(k + 1) * n]
    e = sum((u - v) ** 2 for u, v in zip(p, q)); t = sum(v * v for v in q)
    d = 999.0 if e == 0 else 10 * math.log10(max(t, 1e-30) / e)
    good = d >= 90; ok = ok and good
    print(f"- {s}: 509 against 545 {d:.1f} dB {'ok' if good else 'TOO FAR'}")
sys.stdout.flush(); sys.exit(0 if ok else 1)
PY
rm -f pin.raw dm509.raw
fin $st
