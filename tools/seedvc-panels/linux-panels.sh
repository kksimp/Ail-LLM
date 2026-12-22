#!/usr/bin/env bash
# Lane seedvc-cfm, gate of Ail-LLM PR 548 (Seed-VC estimator on mm32_panels) on ail-linux, after pin-gate-parts.sh PART=pin and
# PART=tests in the same WORK. Separate bookings, any gap between them (4 cores each; minutes are estimates):
#   PART=build     build PR 548 (7500 MB, 20 min)
#   PART=tests     all tests; a failure counts unless the same test fails on PR 545 too, and always for a Seed-VC test (7500 MB, 20 min)
#   PART=parcheck  7500 MB, 10 min
#   PART=fetch     the five checkpoints (2.3 GB from Hugging Face), one weights file, two synthetic clips (3000 MB, 15 min, 10 GB of disk)
#   PART=convert   the same 10 s clip through 545 and 548, 10 steps, twice each: waveforms must agree to 70 dB (4000 MB, 25 min)
#   PART=verdict   GATE GREEN or GATE RED
# Deletes no models or results. WORK=DIR PART=build bash linux-panels.sh ; report: $WORK/report-seedvc.md
set -uo pipefail
PIN=05e2fdaf348ab395132a6c6eb50e592a76fcba33; NEW="${NEW:-6004b24d16c5dff413be542c3802d95ee570985c}"
case "${PART:-}" in build|tests|parcheck|fetch|convert|verdict) ;; *) echo "PART=build|tests|parcheck|fetch|convert|verdict" >&2; exit 2 ;; esac
WORK="${WORK:-$HOME/ail-llm-pin-e2f0}"; mkdir -p "$WORK"; cd "$WORK" || exit 1
R="$WORK/report-seedvc.md"; T0=$SECONDS; st=ok
say() { echo "$*" | tee -a "$R"; }
fin() { say "= $PART $1 ${NEW:0:7}, $((SECONDS - T0)) s"; [ "$1" = ok ]; exit $?; }
need() { [ "$(cat "built-$1" 2>/dev/null)" = "$2" ] && [ -x "$1/build/ail-llm" ] || { say "- $1 is not built at $2; build it first"; fin FAILED; }; }
fails() { grep -E '^FAIL ' "$1" | awk '{print $2}' | sort -u; }
count() { grep -E '^[0-9]+ passed, [0-9]+ failed' "$1" | tail -1; }
say "# PR 548 $PART, $(uname -sm), $(date -u +%FT%RZ), $NEW on $PIN"
export AIL_HUGE_PAGES=1 AIL_THREADS="${AIL_THREADS:-4}"
if [ "$PART" = verdict ]; then
    bad=
    for p in build tests parcheck fetch convert; do
        case "$(grep -E "^= $p (ok|FAILED) ${NEW:0:7}," "$R" | tail -1)" in "= $p ok"*) ;; *) bad="$bad $p" ;; esac
    done
    [ -z "$bad" ] && { say "GATE GREEN"; exit 0; }
    say "GATE RED, failed or not run:$bad"; exit 1
fi
if [ "$PART" = build ]; then
    if [ "$(cat built-svpan 2>/dev/null)" = "$NEW" ] && [ -x svpan/build/ail-llm ]; then say "- already built"; fin ok; fi
    echo building >built-svpan
    [ -d svpan/.git ] || git clone -q https://github.com/kksimp/Ail-LLM svpan || fin FAILED
    if (cd svpan && git fetch -q origin "$NEW" && git checkout -q --detach "$NEW" && env -u AIL AIL_FIX=0 ./run.sh build) >build-svpan.log 2>&1 && [ -x svpan/build/ail-llm ]; then echo "$NEW" >built-svpan; fin ok; fi
    grep -A6 error build-svpan.log | head -30 | tee -a "$R"; tail -5 build-svpan.log | tee -a "$R"; fin FAILED
fi
if [ "$PART" = tests ]; then
    need svpan "$NEW"
    (cd svpan && AIL_FIX=0 .ail-src/ail test src/main.ail) >test-seedvc.log 2>&1; rc=$?
    say "- tests: $(count test-seedvc.log), exit $rc"
    [ $rc = 0 ] && fin ok
    fails test-seedvc.log >fail-seedvc.txt; sed 's/^/  548 fails: /' fail-seedvc.txt | tee -a "$R"
    n=$(count test-seedvc.log | sed -E 's/.* ([0-9]+) failed.*/\1/')
    # A crash or a failure without a name can't be compared, so it counts.
    [ -s fail-seedvc.txt ] && [ "$(wc -l <fail-seedvc.txt)" -eq "${n:-0}" ] || { say "  not every failure has a name in test-seedvc.log"; tail -5 test-seedvc.log | tee -a "$R"; fin FAILED; }
    if grep -qE 'seedvc|sv_' fail-seedvc.txt; then say "  a Seed-VC test fails"; fin FAILED; fi
    need pin "$PIN"
    if [ -z "$(count test.log 2>/dev/null)" ]; then say "  no finished test.log from 545, running its tests"; (cd pin && AIL_FIX=0 .ail-src/ail test src/main.ail) >test.log 2>&1; fi
    say "- tests on 545: $(count test.log)"
    fails test.log >fail-545-sv.txt
    only=$(comm -23 fail-seedvc.txt fail-545-sv.txt)
    [ -z "$only" ] && { say "  every test 548 fails also fails on 545"; fin ok; }
    say "  only 548 fails: $(echo $only)"; fin FAILED
fi
if [ "$PART" = parcheck ]; then
    need svpan "$NEW"
    (cd svpan && env -u AIL AIL_FIX=0 ./run.sh parcheck) >parcheck-seedvc.log 2>&1 || st=FAILED
    say "- parcheck: $(tail -1 parcheck-seedvc.log)"; fin $st
fi
wt=sv/seedvc.safetensors
if [ "$PART" = fetch ]; then
    need pin "$PIN"
    [ "$(df -Pk "$WORK" | awk 'NR==2{print int($4/1048576)}')" -ge 10 ] || { say "- under 10 GB of free disk"; fin FAILED; }
    mkdir -p sv/content
    get() { # file url-path
        [ -s "sv/$1" ] && return 0
        curl -sSfL --retry 3 -o "sv/$1.part" "https://huggingface.co/$2" && mv "sv/$1.part" "sv/$1" || { say "- download failed: $2"; return 1; }
    }
    if [ ! -s "$wt" ]; then
        ps=
        get dit.pth Plachta/Seed-VC/resolve/main/DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth & ps="$ps $!"
        get speaker.bin funasr/campplus/resolve/main/campplus_cn_common.bin & ps="$ps $!"
        get vocoder.pt nvidia/bigvgan_v2_44khz_128band_512x/resolve/main/bigvgan_generator.pt & ps="$ps $!"
        get pitch.pt lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt & ps="$ps $!"
        get content/config.json openai/whisper-small/resolve/main/config.json & ps="$ps $!"
        get content/model.safetensors openai/whisper-small/resolve/main/model.safetensors & ps="$ps $!"
        for p in $ps; do wait $p || st=FAILED; done
        [ $st = ok ] || fin FAILED
        pin/build/ail-llm seedvc weights "$wt.part" --dit sv/dit.pth --speaker sv/speaker.bin --vocoder sv/vocoder.pt --pitch sv/pitch.pt --content sv/content >weights-seedvc.log 2>&1 || { tail -5 weights-seedvc.log | tee -a "$R"; fin FAILED; }
        mv "$wt.part" "$wt"
    fi
# Two voiced synthetic clips: gliding pitch, moving formants, short pauses.
python3 - <<'PY' || fin FAILED
import array, math, random, wave
sr = 44100
def clip(f, base, forms, seed):
    random.seed(seed); x = array.array("h"); ph = 0.0
    for i in range(10 * sr):
        t = i / sr; ph += 2 * math.pi * base * (1 + 0.15 * math.sin(2 * math.pi * 0.7 * t) + 0.02 * math.sin(2 * math.pi * 5.5 * t)) / sr
        env = min(1.0, 8 * abs(math.sin(math.pi * 1.6 * t))) * (0.0 if (t % 2.5) > 2.2 else 1.0)
        s = 0.0
        for h in range(1, 21):
            hz = h * base; a = sum(math.exp(-(((hz - c * (1 + 0.2 * math.sin(2 * math.pi * 1.1 * t + k))) / 180.0) ** 2)) for k, c in enumerate(forms))
            s += (a + 0.03) / h ** 0.5 * math.sin(h * ph)
        x.append(int(max(-1.0, min(1.0, 0.25 * env * s + 0.002 * random.uniform(-1, 1))) * 30000))
    w = wave.open(f, "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(x.tobytes()); w.close()
clip("sv/src.wav", 130.0, (600, 1200, 2500), 1); clip("sv/ref.wav", 210.0, (700, 1600, 2900), 2)
PY
    say "- weights $(($(stat -c %s "$wt") / 1048576)) MB, clips made"; fin ok
fi
# PART=convert
need pin "$PIN"; need svpan "$NEW"
for f in "$wt" sv/src.wav sv/ref.wav; do [ -s "$f" ] || { say "- no $f; run PART=fetch first"; fin FAILED; }; done
for r in 1 2; do for v in pin svpan; do
    o="sv/$v-$r"; pk=0
    SV_PROF=1 "$v/build/ail-llm" seedvc convert "$wt" sv/src.wav sv/ref.wav "$o.wav" --steps 10 >"$o.log" 2>&1 &
    pid=$!
    while kill -0 $pid 2>/dev/null; do m=$(awk '/VmHWM/{print int($2/1024)}' "/proc/$pid/status" 2>/dev/null); [ -n "$m" ] && pk=$m; sleep 1; done
    wait $pid || { tail -5 "$o.log" | tee -a "$R"; say "- convert $v failed"; fin FAILED; }
    say "- $v run $r: $(grep -E '^(load|diffusion|vocoder|total) ' "$o.log" | tr '\n' ';') peak $pk MB"
    say "    $(grep '^step 10' "$o.log")"
done; done
python3 - <<'PY' | tee -a "$R" || st=FAILED
import array, math, struct, sys
def rd(p):
    b = open(p, "rb").read(); i = 12; fmt = None
    while i + 8 <= len(b):
        k, n = b[i:i + 4], struct.unpack("<I", b[i + 4:i + 8])[0]
        if k == b"fmt ": fmt = struct.unpack("<HHIIHH", b[i + 8:i + 24])
        if k == b"data":
            a = array.array("f" if fmt[5] == 32 else "h"); d = b[i + 8:i + 8 + n]; a.frombytes(d[:len(d) // a.itemsize * a.itemsize]); return a
        i += 8 + n + n % 2
a, b = rd("sv/svpan-1.wav"), rd("sv/pin-1.wav")
e = sum((u - v) ** 2 for u, v in zip(a, b)); t = sum(v * v for v in b)
d = 999.0 if e == 0 else 10 * math.log10(max(t, 1e-30) / e)
ok = len(a) == len(b) and t > 0 and d >= 70
print(f"- waveform, panels against PR 545: {d:.1f} dB, {len(a)} and {len(b)} samples {'ok' if ok else 'TOO FAR'}")
sys.stdout.flush(); sys.exit(0 if ok else 1)
PY
fin $st
