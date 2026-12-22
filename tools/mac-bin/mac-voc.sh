#!/usr/bin/env bash
# Lane rec-cpu, Mac job: the voice converter's vocoder before and after Ail-LLM PR 546 (AIL's mm32_panels_at), on ARM64 for the
# first time. Old = main a922a924, New = main de0da6f9 (PR 546 merged). One 10 s clip converted by both, 4 steps, 3 interleaved
# rounds: vocoder time, peak memory, and the two waveforms, which differ only by the vocoder and must agree to 80 dB.
# Each part is its own booking (minutes are estimates):
#   bash mac-voc.sh old     builds Old (7500 MB, 30 min)      bash mac-voc.sh new    builds New (7500 MB, 30 min)
#   bash mac-voc.sh files   the weights file and two clips made with `say` (3000 MB, 10 min); shares ~/ail-train-work/seedvc-mac
#                           with seedvc-cfm/mac-vc.sh and skips what its prep has already made
#   bash mac-voc.sh time    the comparison (all cores, 4500 MB, 15 min, quiet Mac, no GPU); ends in PASS or FAIL (output only)
#   bash mac-voc.sh torch   optional: the engine's own PyTorch worker on the same clip, its vocoder timed (Mac GPU, 6900 MB,
#                           10 min, quiet Mac)
# OLDBIN=FILE NEWBIN=FILE use cross-built ail-llm programs of those two commits; then skip old and new. Use both or neither.
# Downloads no models. Deletes nothing. Stops under 10 GB free disk; stops only its own processes.
set -uo pipefail
OLD=a922a924171da1d0a2b422e26ce2c4afc3549281
NEW=de0da6f9102d6f32bf44d5216223561a383be1d2
PART="${1:-}"
case "$PART" in old|new|files|time|torch) ;; *) echo "usage: bash mac-voc.sh old|new|files|time|torch"; exit 2;; esac
music="$HOME/Documents/Projects/music"
[ -d "$music/engine" ] || music="/Volumes/MacApkDrive/MovedFromMac/Users/macintosh/Documents/Projects/music"
E="$music/engine"; VPY="$E/.venv-vc/bin/python"
W="$HOME/ail-train-work/seedvc-mac"; mkdir -p "$W"; cd "$W" || exit 1
RES="$W/voc-results-$PART-$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$RES"
OUT="$RES/result.md"
put() { echo "$*" | tee -a "$OUT"; }
die() { put "STOP: $*"; exit 1; }
free_gb() { df -g "$HOME" | awk 'NR==2{print $4}'; }
[ "$(free_gb)" -ge 10 ] || die "under 10 GB free disk ($(free_gb) GB)"
if pgrep -x Discord >/dev/null; then die "Discord is open: no heavy work now, run this later"; fi
export HF_HUB_OFFLINE=1
WT="$W/seedvc.safetensors"
OLDBIN="${OLDBIN:-$W/voc-old/build/ail-llm}"; NEWBIN="${NEWBIN:-$W/voc-new/build/ail-llm}"
put "# vocoder, $PART, $(sysctl -n machdep.cpu.brand_string), $(($(sysctl -n hw.memsize) / 1073741824)) GB, $(date -u)"

if [ "$PART" = old ] || [ "$PART" = new ]; then
    d="voc-$PART"; [ "$PART" = old ] && sha=$OLD || sha=$NEW
    [ -d "$d/.git" ] || git clone -q https://github.com/kksimp/Ail-LLM "$d" || die "clone failed"
    { git -C "$d" fetch -q origin && git -C "$d" checkout -q -f --detach "$sha"; } || die "checkout $sha failed"
    (cd "$d" && env -u AIL AIL_FIX=0 ./run.sh build) >"$RES/build.log" 2>&1 || { grep -A6 error "$RES/build.log" | head -30; die "build failed"; }
    put "built $PART $(git -C "$d" rev-parse --short HEAD), AIL $(cut -c1-9 "$d/.ail-version"), free disk $(free_gb) GB"; exit 0
fi

if [ "$PART" = files ]; then
    LLM="$NEWBIN"; [ -x "$LLM" ] || LLM="$OLDBIN"; [ -x "$LLM" ] || die "build old or new first"
    if [ -s "$WT" ]; then put "weights are already there"; else
    [ -x "$VPY" ] || die "no $VPY"
    # The files vc_run.py loads, from the engine's caches, linked in $W/src (the engine's files are only read).
    "$VPY" - "$E/seed-vc" "$W/src" >"$RES/src.log" 2>&1 <<'PY' || { tail -5 "$RES/src.log"; die "the engine's checkpoints are not all there"; }
import os, sys
sv, out = sys.argv[1], sys.argv[2]
os.chdir(sv); os.environ["HF_HUB_CACHE"] = os.path.abspath("./checkpoints/hf_cache"); sys.path.insert(0, sv)
import yaml
from hf_utils import load_custom_model_from_hf as get
from huggingface_hub import hf_hub_download
ck, cf = get("Plachta/Seed-VC", "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth", "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml")
p = yaml.safe_load(open(cf))["model_params"]
files = {"dit.pth": ck, "speaker.bin": get("funasr/campplus", "campplus_cn_common.bin", config_filename=None),
         "vocoder.pt": hf_hub_download(p["vocoder"]["name"], "bigvgan_generator.pt"),
         "pitch.pt": get("lj1995/VoiceConversionWebUI", "rmvpe.pt", None)}
for f in ("config.json", "model.safetensors"):
    files["content/" + f] = hf_hub_download(p["speech_tokenizer"]["name"], f)
os.makedirs(out + "/content", exist_ok=True)
for n, f in files.items():
    d = os.path.join(out, n)
    if not os.path.lexists(d): os.symlink(os.path.realpath(f), d)
    print(n, os.path.getsize(d))
PY
    put "engine files: $(tr '\n' ';' <"$RES/src.log")"
        [ "$(free_gb)" -ge 13 ] || die "the weights file needs about 2 GB and 10 GB must stay free ($(free_gb) GB)"
        "$LLM" seedvc weights "$WT.part" --dit src/dit.pth --speaker src/speaker.bin --vocoder src/vocoder.pt --pitch src/pitch.pt --content src/content >"$RES/weights.log" 2>&1 \
            || { tail -5 "$RES/weights.log"; die "weights failed"; }
        mv "$WT.part" "$WT"
    fi
    put "weights $(($(stat -f %z "$WT") / 1048576)) MB"
    if [ -s src10.wav ] && [ -s ref10.wav ]; then put "clips are already there"; else
    # Two voices reading other lines, 44.1 kHz mono, cut or padded to exactly 10 s.
    voices="$(say -v '?' | awk '/en_(US|GB|AU)/{print $1}' | grep -xE 'Samantha|Daniel|Alex|Karen|Fred|Kathy' | sort -u | head -2 | tr '\n' ' ')"
    set -- $voices; [ $# -eq 2 ] || die "needs two English voices, found: $voices"
    say -v "$1" -o src.aiff "The lookout signalled the three master from Smyrna, Trieste and Naples. The harbour pilot put off at once, and rounding the castle got on board the vessel between the cape and the island. The crowd on the quay had already gathered." || die "say failed"
    say -v "$2" -o ref.aiff "The boat went slowly past the harbour wall while the evening bells were ringing in the town. Nobody on the pier could tell how long the crossing had taken, or why the lamps were still dark so late in the year." || die "say failed"
    for f in src ref; do afconvert -f WAVE -d LEI16@44100 -c 1 $f.aiff $f-full.wav || die "afconvert failed"; done
    python3 - <<'PY' || die "clips failed"
import wave
for f in ("src", "ref"):
    r = wave.open(f + "-full.wav"); b = r.readframes(441000); b += b"\0" * (882000 - len(b))
    o = wave.open(f + "10.wav", "wb"); o.setnchannels(1); o.setsampwidth(2); o.setframerate(44100); o.writeframes(b); o.close()
    print(f, "full length %.1f s" % (r.getnframes() / 44100))
PY
    put "clips: 10 s source ($1), 10 s reference ($2)"
    fi
    put "files ok, free disk $(free_gb) GB"; exit 0
fi

for f in "$WT" src10.wav ref10.wav; do [ -s "$f" ] || die "missing $f: run files first"; done
put "load before: $(sysctl -n vm.loadavg)"
# timed LABEL LIMIT_S LOG cmd...
timed() {
    local label="$1" limit="$2" lf="$3" t0=$SECONDS r why="" pid rc; shift 3
    /usr/bin/time -l "$@" >"$lf" 2>&1 &
    pid=$!
    while kill -0 $pid 2>/dev/null; do
        sleep 2
        r=$(ps -axo ppid=,rss= | awk -v p=$pid '$1 == p {s += $2} END {print int(s / 1024)}')
        [ "${r:-0}" -gt 6900 ] && why="over 6900 MB"
        [ "$(free_gb)" -lt 10 ] && why="swap took the disk under 10 GB"
        [ $((SECONDS - t0)) -gt "$limit" ] && why="past $limit s"
        if [ -n "$why" ]; then pkill -P $pid; break; fi
    done
    wait $pid; rc=$?
    if [ -n "$why" ] || [ $rc != 0 ]; then put "- $label: FAILED (${why:-exit $rc})"; tail -5 "$lf" | tee -a "$OUT"; return 1; fi
    put "- $label: $(awk '/ real /{print $1}' "$lf" | tail -1) s wall, max RSS $(awk '/maximum resident/{print int($1/1048576)}' "$lf") MB, footprint $(awk '/peak memory footprint/{print int($1/1048576)}' "$lf") MB"
}
if [ "$PART" = torch ]; then
    [ -x "$VPY" ] && [ -f "$E/vc_run.py" ] || die "the engine's PyTorch worker is not here"
# The engine's worker as it runs, with loading and the diffusion timed (the GPU waited for at each end).
cat >"$RES/drive.py" <<'PY'
import os, sys, time
eng, jobs = sys.argv[1], sys.argv[2]
sys.path.insert(0, eng)
import vc_run
os.chdir(vc_run.SEEDVC); sys.path.insert(0, vc_run.SEEDVC)
import inference as I, torch
def sync():
    if torch.backends.mps.is_available(): torch.mps.synchronize()
def timed(name, f):
    def g(*a, **k):
        sync(); t = time.time(); r = f(*a, **k); sync()
        print("STAGE %s %.2f s" % (name, time.time() - t), flush=True)
        return r
    return g
real = I.load_models
def load(args):
    m = list(timed("load", real)(args))
    m[0].cfm.inference = timed("diffusion", m[0].cfm.inference)
    m[3] = timed("vocoder", m[3])  # inference.py: model, semantic_fn, f0_fn, vocoder_fn, ...
    return tuple(m)
I.load_models = load
sys.argv = ["vc_run.py", jobs]
vc_run.main()
PY
"$VPY" - "$W" "$RES" <<'PY'
import json, sys
w, r = sys.argv[1:3]
json.dump({"ref": w + "/ref10.wav", "steps": 4, "shift": 0, "checkpoint": None, "config": None,
           "chunks": [[w + "/src10.wav", r + "/torch1"], [w + "/src10.wav", r + "/torch2"]]}, open(r + "/jobs.json", "w"))
PY
    timed "engine vc_run.py, 2 conversions" 900 "$RES/torch.log" "$VPY" "$RES/drive.py" "$E" "$RES/jobs.json" || die "the PyTorch run failed"
    # One process, the clip twice (the first warms the GPU up); a clip's vocoder time is the sum of its pieces' lines.
    grep -E '^STAGE|RTF' "$RES/torch.log" | sed 's/^/    /' | tee -a "$OUT"
    put "all vocoder calls of both conversions: $(awk '/^STAGE vocoder/{n++; s += $3} END{printf "%d calls, %.2f s", n, s}' "$RES/torch.log")"
    put "done $(date -u), results $RES"; exit 0
fi

for f in "$OLDBIN" "$NEWBIN"; do [ -x "$f" ] || die "missing $f: run old and new first"; done
put "Old $OLD, New $NEW"; put "programs: $OLDBIN, $NEWBIN"
for r in 1 2 3; do for v in old new; do
    [ $v = old ] && b="$OLDBIN" || b="$NEWBIN"
    timed "$v run $r" 600 "$RES/$v$r.log" "$b" seedvc convert "$WT" src10.wav ref10.wav "$RES/$v$r.wav" --steps 4 || { put "FAIL"; exit 1; }
    put "    $(grep -E '^(load|diffusion|vocoder|total) ' "$RES/$v$r.log" | tr '\n' ';')"
done; done
put "load after: $(sysctl -n vm.loadavg)"
python3 - "$RES" <<'PY' | tee -a "$OUT"
import array, math, re, statistics, struct, sys
R = sys.argv[1]
def rd(p):
    b = open(p, "rb").read(); i = 12; fmt = None
    while i + 8 <= len(b):
        k, n = b[i:i + 4], struct.unpack("<I", b[i + 4:i + 8])[0]
        if k == b"fmt ": fmt = struct.unpack("<HHIIHH", b[i + 8:i + 24])
        if k == b"data":
            a = array.array("f" if fmt[5] == 32 else "h"); d = b[i + 8:i + 8 + n]; a.frombytes(d[:len(d) // a.itemsize * a.itemsize]); return a
        i += 8 + n + n % 2
a, b = rd(f"{R}/new1.wav"), rd(f"{R}/old1.wav")
e = sum((u - v) ** 2 for u, v in zip(a, b)); t = sum(v * v for v in b)
d = 999.0 if e == 0 else 10 * math.log10(max(t, 1e-30) / e)
ok = len(a) == len(b) and t > 0 and d >= 80
print(f"waveform, New against Old: {d:.1f} dB, {len(a)} and {len(b)} samples")
ms = {v: [int(m[1]) for r in (1, 2, 3) for m in [re.search(r"^vocoder (\d+) ms", open(f"{R}/{v}{r}.log").read(), re.M)] if m] for v in ("old", "new")}
if len(ms["old"]) == len(ms["new"]) == 3:
    o, n = statistics.median(ms["old"]), statistics.median(ms["new"])
    print(f"vocoder, median of 3: Old {o:.0f} ms, New {n:.0f} ms, {o / n:.2f}x")
else: print("vocoder times are missing from the logs"); ok = False
print("PASS" if ok else "FAIL"); sys.stdout.flush(); sys.exit(0 if ok else 1)
PY
rc=$?
put "done $(date -u), free disk $(free_gb) GB, results $RES"; exit $rc
