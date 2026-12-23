#!/usr/bin/env bash
# Lane seedvc-cfm, Mac job 3: the rest of the voice converter on the GPU (pitch network, length regulator), and a job's pieces
# through each network together, against main; then a whole 3-minute vocal, cut in pieces as the app cuts it, against main and
# against the engine's PyTorch worker, for time, memory and output.
#   BASE=/path/to/main's-ail-llm NEW=/path/to/ail-llm bash mac-rest.sh        PARTS="short song torch" picks what runs.
# Needs mac-vc.sh prep's files in ~/ail-train-work/seedvc-mac. One process at a time. short and song stay under 2 GB; torch is the
# engine's worker, about 6.1 GB. Downloads and deletes nothing; stops under 10 GB free disk or with Discord open.
set -uo pipefail
W="$HOME/ail-train-work/seedvc-mac"; WT="$W/seedvc.safetensors"
: "${BASE:?set BASE}" "${NEW:?set NEW}"; PARTS="${PARTS:-short song torch}"
music="$HOME/Documents/Projects/music"; [ -d "$music/engine" ] || music="/Volumes/MacApkDrive/MovedFromMac/Users/macintosh/Documents/Projects/music"
E="$music/engine"; VPY="$E/.venv-vc/bin/python"
RES="$W/results-rest-$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$RES" "$W/last"; cd "$W" || exit 1
OUT="$RES/result.md"
put() { echo "$*" | tee -a "$OUT"; }
die() { put "STOP: $*"; exit 1; }
free_gb() { df -g "$HOME" | awk 'NR==2{print $4}'; }
ok() { [ "$(free_gb)" -ge 10 ] || die "under 10 GB free disk"; if pgrep -x Discord >/dev/null; then die "Discord is open"; fi; }
for f in "$BASE" "$NEW" "$WT" src10.wav ref10.wav "$VPY"; do [ -s "$f" ] || die "missing $f"; done
export HF_HUB_OFFLINE=1
ok; put "# seedvc-cfm, the rest on the GPU, $(sysctl -n machdep.cpu.brand_string), $(date -u), load $(sysctl -n vm.loadavg); base $(shasum -a 256 "$BASE" | cut -c1-12), new $(shasum -a 256 "$NEW" | cut -c1-12)"
line() { put "- $1: $(awk '/ real /{print $1}' "$RES/$1.log" | tail -1) s wall, footprint $(awk '/peak memory footprint/{print int($1/1048576)}' "$RES/$1.log") MB; $(grep -E '^(load|resample|content|mel|mels, speaker|speaker|pitch|regulator|diffusion|vocoder|total)( --gpu:.*| [0-9]+ ms.*)$|layers up' "$RES/$1.log" | tr '\n' ';')"; grep -iE 'runs on the CPU|CPU does|error' "$RES/$1.log" | head -4 | tee -a "$OUT"; }
run() { # name binary-or-command args...
    local n="$1"; shift; ok
    /usr/bin/time -l "$@" >"$RES/$n.log" 2>&1; local rc=$?
    [ $rc = 0 ] || { put "- $n: exit $rc: $(tail -3 "$RES/$n.log")"; return 1; }
}
case " $PARTS " in *" short "*)
    put ""; put "## 10 s clip, 10 s reference, 30 steps"
    for r in 1 2 3; do for k in base new; do
        if [ $k = base ]; then b="$BASE"; else b="$NEW"; fi
        SV_PROF=x run "$k$r" "$b" seedvc convert "$WT" src10.wav ref10.wav "$RES/$k$r.wav" --steps 30 --gpu && line "$k$r"
    done; done
    # the same build with std.gpu.dense's products in place of the packed ones,
    SV_GPU_PACK=0 SV_PROF=x run nopack "$NEW" seedvc convert "$WT" src10.wav ref10.wav "$RES/nopack.wav" --steps 30 --gpu && line nopack
    cmp "$RES/nopack.wav" "$RES/new1.wav" >/dev/null && put "- packed and plain products: the same bytes" || put "- packed and plain products: DIFFERENT bytes"
    SV_GPU_CHECK=1 run check "$NEW" seedvc convert "$WT" src10.wav ref10.wav "$RES/check.wav" --steps 1 --gpu && grep check "$RES/check.log" | tee -a "$OUT";;
esac
case " $PARTS " in *" song "*|*" torch "*)
    # Three minutes of a built-in voice, cut at its quietest moments into pieces of 7.2 to 12 s, each padded to 12 s, as voice.py does.
    if [ ! -s song.wav ]; then
        t="The lookout signalled the three master from Smyrna, Trieste and Naples. The harbour pilot put off at once, and rounding the castle got on board the vessel between the cape and the island. The crowd on the quay had already gathered. The boat went slowly past the harbour wall while the evening bells were ringing in the town. Nobody on the pier could tell how long the crossing had taken, or why the lamps were still dark so late in the year. "
        say -v "$(say -v '?' | awk '/en_(US|GB|AU)/{print $1}' | grep -xE 'Samantha|Daniel|Alex|Karen|Fred|Kathy' | sort -u | head -1)" -o song.aiff "$t$t$t$t$t$t$t$t$t$t" || die "say failed"
        afconvert -f WAVE -d LEI16@44100 -c 1 song.aiff song.wav || die "afconvert failed"
    fi
    "$VPY" - "$W" "$RES" <<'PY' | tee -a "$OUT" || die "cutting failed"
import json, sys, wave, os, numpy as np
w, res = sys.argv[1:3]; sr = 44100
r = wave.open(w + "/song.wav"); v = np.frombuffer(r.readframes(180 * sr), "<i2"); n = len(v)
hop = int(.02 * sr); e = np.array([np.mean(v[i:i + hop].astype(float) ** 2) for i in range(0, n - hop, hop)])
cuts, pos = [0], 0
while n - pos > 12 * sr:
    a, b = (pos + int(7.2 * sr)) // hop, min(len(e), (pos + 12 * sr) // hop)
    pos = (a + int(np.argmin(e[a:b]))) * hop; cuts.append(pos)
cuts.append(n); ps = list(zip(cuts[:-1], cuts[1:])); os.makedirs(res + "/in", exist_ok=True)
for k, (a, b) in enumerate(ps):
    o = wave.open("%s/in/in%03d.wav" % (res, k), "wb"); o.setnchannels(1); o.setsampwidth(2); o.setframerate(sr)
    o.writeframes(np.concatenate([v[a:b], np.zeros(12 * sr - (b - a), "<i2")]).tobytes()); o.close()
json.dump(ps, open(res + "/pieces.json", "w"))
for who in ("songnew1", "songbase1", "songnew2", "songtorch"):
    json.dump({"ref": w + "/ref10.wav", "steps": 30, "shift": 0, "checkpoint": None, "config": None,
               "chunks": [["%s/in/in%03d.wav" % (res, k), "%s/%s/%03d" % (res, who, k)] for k in range(len(ps))]}, open("%s/%s.json" % (res, who), "w"))
print("\n## A %.0f s vocal in %d pieces, 10 s reference, 30 steps" % (n / sr, len(ps)))
PY
esac
case " $PARTS " in *" song "*)
    for n in songnew1 songbase1 songnew2; do
        case $n in songbase*) b="$BASE";; *) b="$NEW";; esac
        SV_PROF=x run $n "$b" seedvc run "$WT" "$RES/$n.json" --gpu && line $n
    done;;
esac
case " $PARTS " in *" torch "*)
    run songtorch "$VPY" "$E/vc_run.py" "$RES/songtorch.json" && line songtorch;;
esac
"$VPY" - "$RES" 2>"$RES/corr.log" <<'PY' | tee -a "$OUT"
import sys, os, glob, json, numpy as np, librosa
r = sys.argv[1]; L = lambda p: librosa.load(p, sr=44100)[0]
mel = lambda y: np.log(librosa.feature.melspectrogram(y=y, sr=44100, n_mels=128) + 1e-5)
db = lambda a, b: 10 * np.log10((a ** 2).sum() / max(((a - b) ** 2).sum(), 1e-30))
if os.path.exists(r + "/base1.wav") and os.path.exists(r + "/new1.wav"):
    a, b = L(r + "/base1.wav"), L(r + "/new1.wav"); print("- 10 s, new against base: waveform %.1f dB, log-mel correlation %.4f" % (db(a, b), np.corrcoef(mel(a).ravel(), mel(b).ravel())[0, 1]))
if os.path.exists(r + "/pieces.json"):
    ps = json.load(open(r + "/pieces.json")); s = {}
    for who in ("songbase1", "songnew1", "songnew2", "songtorch"):
        f = [glob.glob("%s/%s/%03d/*.wav" % (r, who, k)) for k in range(len(ps))]
        if all(f): s[who] = np.concatenate([np.pad(y, (0, max(0, b - a - len(y)))) for (a, b), y in ((p, L(g[0])[:p[1] - p[0]]) for p, g in zip(ps, f))])
    ks = list(s)
    for i in range(len(ks)):
        for j in range(i): print("- song, %s against %s: log-mel correlation %.4f, level %.2f dB apart" % (ks[i], ks[j], np.corrcoef(mel(s[ks[i]]).ravel(), mel(s[ks[j]]).ravel())[0, 1], 10 * np.log10((s[ks[i]] ** 2).mean() / (s[ks[j]] ** 2).mean())))
PY
put "done $(date -u), load $(sysctl -n vm.loadavg), free disk $(free_gb) GB, results $RES"
