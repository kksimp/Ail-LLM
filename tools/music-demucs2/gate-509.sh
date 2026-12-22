#!/usr/bin/env bash
# Gate for Ail-LLM PR 509 (Demucs products on mm32_panels) on ail-linux, after pin-gate.sh and on the same lease: build, all tests,
# parcheck, then the same synthetic 20 s song through PR 545 and PR 509: stems must agree to 90 dB or better, times printed.
# About 4 cores, 7500 MB (the build), 30 min est. Works in $WORK only.   WORK=DIR bash gate-509.sh ; report: $WORK/report-509.md
set -uo pipefail
PIN=05e2fdaf348ab395132a6c6eb50e592a76fcba33; NEW=918263d97850a73a25b5a86616577b0eeac383dd
WHASH=d9fa14133cfcc034a6758923bb3a8ca9f8dfd0b582134643bbf83f72c17576dd
WORK=${WORK:-$HOME/ail-llm-pin-e2f0}; mkdir -p "$WORK"; cd "$WORK" || exit 1
R=$WORK/report-509.md; echo "# PR 509 gate $(uname -sm) $(date -u +%FT%RZ)" > "$R"
say() { echo "$*" | tee -a "$R"; }
bad=0; fail() { say "- FAILED: $*"; bad=1; }
export AIL_HUGE_PAGES=1
for v in pin dm509; do
  [ "$v" = pin ] && c=$PIN || c=$NEW
  if [ "$(git -C "$v" rev-parse HEAD 2>/dev/null)" = "$c" ] && [ -x "$v/build/ail-llm" ]; then say "- $v: $c already built"; continue; fi
  [ -d "$v/.git" ] || git clone -q https://github.com/kksimp/Ail-LLM "$v" || { fail "clone $v"; exit 1; }
  ( cd "$v" && git fetch -q origin "$c" && git checkout -q --detach "$c" && rm -f build/ail-llm && ./run.sh build > "../build-$v.log" 2>&1 )
  [ -x "$v/build/ail-llm" ] && [ "$(git -C "$v" rev-parse HEAD)" = "$c" ] || { fail "build $v"; tail -15 "build-$v.log" | tee -a "$R"; exit 1; }
  say "- build $v $c ok"
done
cd dm509 || exit 1
if .ail-src/ail test src/main.ail > ../test-509.log 2>&1; then say "- tests: $(tail -1 ../test-509.log)"; else fail "tests: $(tail -2 ../test-509.log | tr '\n' ' ')"; fi
if ./run.sh parcheck > ../parcheck-509.log 2>&1; then say "- parcheck clean"; else fail "parcheck: $(tail -3 ../parcheck-509.log | tr '\n' ' ')"; fi
cd "$WORK" || exit 1
w=$WORK/htdemucs-955717e8.safetensors
if [ "$(sha256sum "$w" 2>/dev/null | cut -c1-64)" != "$WHASH" ]; then
  curl -sSfL -o "$w" https://huggingface.co/adefossez/HTDemucs/resolve/main/955717e8.safetensors || { fail "weights download"; exit 1; }
  [ "$(sha256sum "$w" | cut -c1-64)" = "$WHASH" ] || { fail "weights hash"; exit 1; }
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
  "$v/build/ail-llm" demucs "$w" s20.wav --raw "$v.raw" -o "stems-$v" > "dm-$v.txt" 2>&1 || fail "demucs $v: $(tail -1 "dm-$v.txt")"
  say "  $v: $(tail -1 "dm-$v.txt")"
done; done
if python3 - <<'PY' | tee -a "$R"; then :; else bad=1; fi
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
[ $bad = 0 ] && say "GATE GREEN" || say "GATE RED"
exit $bad
