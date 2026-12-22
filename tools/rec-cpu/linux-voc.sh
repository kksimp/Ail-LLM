#!/usr/bin/env bash
# Lane rec-cpu, gate of Ail-LLM PR 546 (Seed-VC vocoder on mm32_panels_at) on ail-linux (4 cores, 8 GB, AVX2).
# Old = 05e2fda, the "pin" build of pin-gate-parts.sh in the same WORK: main c30f96b differs from it only in gq35.ail and docs.
# Separate bookings, any gap between them (4 cores each; minutes are estimates):
#   PART=build     build PR 546 (7500 MB, 20 min)
#   PART=tests     all tests; a failure counts unless the same test fails on Old too, and always for a Seed-VC test (7500 MB, 20 min)
#   PART=parcheck  7500 MB, 10 min
#   PART=fetch     the five checkpoints (2.3 GB from Hugging Face), one weights file, two synthetic clips (3000 MB, 15 min,
#                  10 GB of disk). The same files as seedvc-cfm/linux-panels.sh makes (PR 548): instant if that has run
#   PART=convert   the same 10 s clip through Old and New, 4 steps, 3 interleaved rounds: vocoder times and peak memory; the
#                  diffusion is the same code, so the waveforms differ only by the vocoder and must agree to 80 dB
#                  (5000 MB, 20 min, nothing else running, or the times mean nothing)
#   PART=verdict   GATE GREEN or GATE RED (speed is reported, not judged)
# Deletes no models or results. WORK=DIR PART=build bash linux-voc.sh ; report: $WORK/report-voc.md
set -uo pipefail
OLD=05e2fdaf348ab395132a6c6eb50e592a76fcba33; NEW="${NEW:-417d021e31de7e0168272d99af20d17d58d1b4b4}"
case "${PART:-}" in build|tests|parcheck|fetch|convert|verdict) ;; *) echo "PART=build|tests|parcheck|fetch|convert|verdict" >&2; exit 2 ;; esac
WORK="${WORK:-$HOME/ail-llm-pin-e2f0}"; mkdir -p "$WORK"; cd "$WORK" || exit 1
R="$WORK/report-voc.md"; T0=$SECONDS; st=ok
say() { echo "$*" | tee -a "$R"; }
fin() { say "= $PART $1 ${NEW:0:7}, $((SECONDS - T0)) s"; [ "$1" = ok ]; exit $?; }
need() { [ "$(cat "built-$1" 2>/dev/null)" = "$2" ] && [ -x "$1/build/ail-llm" ] || { say "- $1 is not built at $2; build it first"; fin FAILED; }; }
fails() { grep -E '^FAIL ' "$1" | awk '{print $2}' | sort -u; }
count() { grep -E '^[0-9]+ passed, [0-9]+ failed' "$1" | tail -1; }
say "# PR 546 $PART, $(uname -sm), $(date -u +%FT%RZ), $NEW against $OLD"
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
    if [ "$(cat built-svvoc 2>/dev/null)" = "$NEW" ] && [ -x svvoc/build/ail-llm ]; then say "- already built"; fin ok; fi
    echo building >built-svvoc
    [ -d svvoc/.git ] || git clone -q https://github.com/kksimp/Ail-LLM svvoc || fin FAILED
    if (cd svvoc && git fetch -q origin "$NEW" && git checkout -q --detach "$NEW" && rm -f build/ail-llm && env -u AIL AIL_FIX=0 ./run.sh build) >build-svvoc.log 2>&1 && [ -x svvoc/build/ail-llm ]; then echo "$NEW" >built-svvoc; fin ok; fi
    grep -A6 error build-svvoc.log | head -30 | tee -a "$R"; tail -5 build-svvoc.log | tee -a "$R"; fin FAILED
fi
if [ "$PART" = tests ]; then
    need svvoc "$NEW"
    (cd svvoc && AIL_FIX=0 .ail-src/ail test src/main.ail) >test-voc.log 2>&1; rc=$?
    say "- tests: $(count test-voc.log), exit $rc"
    [ $rc = 0 ] && fin ok
    fails test-voc.log >fail-voc.txt; sed 's/^/  546 fails: /' fail-voc.txt | tee -a "$R"
    n=$(count test-voc.log | sed -E 's/.* ([0-9]+) failed.*/\1/')
    # A crash or a failure without a name can't be compared, so it counts.
    [ -s fail-voc.txt ] && [ "$(wc -l <fail-voc.txt)" -eq "${n:-0}" ] || { say "  not every failure has a name in test-voc.log"; tail -5 test-voc.log | tee -a "$R"; fin FAILED; }
    if grep -qE 'seedvc|sv_' fail-voc.txt; then say "  a Seed-VC test fails"; fin FAILED; fi
    need pin "$OLD"
    f=test.log
    if [ -z "$(count $f 2>/dev/null)" ]; then f=test-old-voc.log; say "  no finished test.log from Old, running its tests"; (cd pin && AIL_FIX=0 .ail-src/ail test src/main.ail) >$f 2>&1; fi
    say "- tests on Old: $(count $f)"
    fails $f >fail-old-voc.txt
    only=$(comm -23 fail-voc.txt fail-old-voc.txt)
    [ -z "$only" ] && { say "  every test 546 fails also fails on Old"; fin ok; }
    say "  only 546 fails: $(echo $only)"; fin FAILED
fi
if [ "$PART" = parcheck ]; then
    need svvoc "$NEW"
    (cd svvoc && env -u AIL AIL_FIX=0 ./run.sh parcheck) >parcheck-voc.log 2>&1 || st=FAILED
    say "- parcheck: $(tail -1 parcheck-voc.log)"; fin $st
fi
wt=sv/seedvc.safetensors
if [ "$PART" = fetch ]; then
    need pin "$OLD"
    [ -s "$wt" ] || [ "$(df -Pk "$WORK" | awk 'NR==2{print int($4/1048576)}')" -ge 10 ] || { say "- under 10 GB of free disk"; fin FAILED; }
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
need pin "$OLD"; need svvoc "$NEW"
for f in "$wt" sv/src.wav sv/ref.wav; do [ -s "$f" ] || { say "- no $f; run PART=fetch first"; fin FAILED; }; done
say "- load $(cut -d' ' -f1-3 /proc/loadavg), $(lscpu | sed -n 's/^Model name: *//p')"
for r in 1 2 3; do for v in pin svvoc; do
    o="sv/voc-$v-$r"; pk=0
    "$v/build/ail-llm" seedvc convert "$wt" sv/src.wav sv/ref.wav "$o.wav" --steps 4 >"$o.log" 2>&1 &
    pid=$!
    while kill -0 $pid 2>/dev/null; do m=$(awk '/VmHWM/{print int($2/1024)}' "/proc/$pid/status" 2>/dev/null); [ -n "$m" ] && pk=$m; sleep 1; done
    wait $pid || { tail -5 "$o.log" | tee -a "$R"; say "- convert $v failed"; fin FAILED; }
    n=$v; [ $v = pin ] && n=Old; [ $v = svvoc ] && n=New
    say "- $n run $r: $(grep -E '^(load|diffusion|vocoder|total) ' "$o.log" | tr '\n' ';') peak $pk MB"
done; done
python3 - <<'PY' | tee -a "$R" || st=FAILED
import array, math, re, statistics, struct, sys
def rd(p):
    b = open(p, "rb").read(); i = 12; fmt = None
    while i + 8 <= len(b):
        k, n = b[i:i + 4], struct.unpack("<I", b[i + 4:i + 8])[0]
        if k == b"fmt ": fmt = struct.unpack("<HHIIHH", b[i + 8:i + 24])
        if k == b"data":
            a = array.array("f" if fmt[5] == 32 else "h"); d = b[i + 8:i + 8 + n]; a.frombytes(d[:len(d) // a.itemsize * a.itemsize]); return a
        i += 8 + n + n % 2
a, b = rd("sv/voc-svvoc-1.wav"), rd("sv/voc-pin-1.wav")
e = sum((u - v) ** 2 for u, v in zip(a, b)); t = sum(v * v for v in b)
d = 999.0 if e == 0 else 10 * math.log10(max(t, 1e-30) / e)
ok = len(a) == len(b) and t > 0 and d >= 80
print(f"- waveform, New against Old: {d:.1f} dB, {len(a)} and {len(b)} samples {'ok' if ok else 'TOO FAR'}")
def ms(v):
    x = [re.search(r"^vocoder (\d+) ms", open(f"sv/voc-{v}-{r}.log").read(), re.M) for r in (1, 2, 3)]
    return [int(m[1]) for m in x if m]
o, n = ms("pin"), ms("svvoc")
if o and n: print(f"- vocoder, median: Old {statistics.median(o):.0f} ms, New {statistics.median(n):.0f} ms, {statistics.median(o) / statistics.median(n):.2f}x")
else: print("- no vocoder times in the logs"); ok = False
sys.stdout.flush(); sys.exit(0 if ok else 1)
PY
fin $st
