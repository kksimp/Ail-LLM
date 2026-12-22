#!/usr/bin/env bash
# Lane seedvc-cfm, Mac job: the voice converter, ail-llm (the CPU path, and its diffusion and vocoder on the GPU with --gpu) against the engine's own PyTorch worker
# (vc_run.py on the Mac GPU, half precision), same 10 s clip and 10 s reference, 30 steps. Both clips are made here
# with `say` (two built-in voices), so no recording of anyone is used or leaves the Mac. Deletes nothing.
#   bash mac-vc.sh prep    checks the engine's files, builds ail-llm, writes its weights file, makes the clips.
#                          BIN=FILE takes a ready ail-llm (cross-built) in place of building.
#   bash mac-vc.sh time    stage times and peak memory. Needs the Mac quiet, and the GPU. PARTS picks what runs, in order:
#                          PARTS="gpu cpu torch" (the default); each works alone. gpu and cpu are ail-llm (under 2 GB),
#                          torch is the engine's worker (about 5.4 GB, so it may swap). The last wav of each kind is kept in
#                          $W/last, so the comparisons at the end cover parts run at other times too.
# Downloads no models (Hugging Face offline). Stops under 10 GB free disk; a run over 6900 MB, past its limit or taking the disk under 10 GB is
# stopped (only this job's own process). Everything is under ~/ail-train-work/seedvc-mac.
set -uo pipefail
SHA="${SHA:-a6388cd6d6bea6326ee2b96cec28ec594460ab71}"
PART="${1:-}"
case "$PART" in prep|time) ;; *) echo "usage: bash mac-vc.sh prep|time"; exit 2;; esac
music="$HOME/Documents/Projects/music"
[ -d "$music/engine" ] || music="/Volumes/MacApkDrive/MovedFromMac/Users/macintosh/Documents/Projects/music"
E="$music/engine"; VPY="$E/.venv-vc/bin/python"
W="$HOME/ail-train-work/seedvc-mac"; mkdir -p "$W"; cd "$W" || exit 1
RES="$W/results-$PART-$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$RES"
OUT="$RES/result.md"
put() { echo "$*" | tee -a "$OUT"; }
die() { put "STOP: $*"; exit 1; }
free_gb() { df -g "$HOME" | awk 'NR==2{print $4}'; }
[ -x "$VPY" ] || die "no $VPY"
[ -f "$E/vc_run.py" ] || die "no $E/vc_run.py"
[ "$(free_gb)" -ge 10 ] || die "under 10 GB free disk ($(free_gb) GB)"
if pgrep -x Discord >/dev/null; then die "Discord is open: no heavy work now, run this later"; fi
export HF_HUB_OFFLINE=1
LLM="${BIN:-$W/Ail-LLM/build/ail-llm}"; WT="$W/seedvc.safetensors"
put "# voice converter, $PART, $(sysctl -n machdep.cpu.brand_string), $(($(sysctl -n hw.memsize) / 1073741824)) GB, $(date -u)"

if [ "$PART" = prep ]; then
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
    if [ -z "${BIN:-}" ]; then
        [ -d Ail-LLM/.git ] || git clone -q https://github.com/kksimp/Ail-LLM || die "clone failed"
        { git -C Ail-LLM fetch -q origin && git -C Ail-LLM checkout -q -f --detach "$SHA"; } || die "checkout $SHA failed"
        (cd Ail-LLM && env -u AIL AIL_FIX=0 ./run.sh build) >"$RES/build.log" 2>&1 || { grep -A6 error "$RES/build.log" | head -30; die "build failed"; }
        put "built ail-llm $(git -C Ail-LLM rev-parse --short HEAD), AIL $(cut -c1-9 Ail-LLM/.ail-version)"
    else put "ready binary $BIN, $(shasum -a 256 "$BIN" | cut -c1-12)"; fi
    if [ ! -s "$WT" ]; then
        [ "$(free_gb)" -ge 13 ] || die "the weights file needs about 2 GB and 10 GB must stay free ($(free_gb) GB)"
        "$LLM" seedvc weights "$WT.part" --dit src/dit.pth --speaker src/speaker.bin --vocoder src/vocoder.pt --pitch src/pitch.pt --content src/content >"$RES/weights.log" 2>&1 \
            || { tail -5 "$RES/weights.log"; die "weights failed"; }
        mv "$WT.part" "$WT"
    fi
    put "weights $(($(stat -f %z "$WT") / 1048576)) MB"
    # Two voices reading other lines, 44.1 kHz mono, cut or padded to exactly 10 s.
    voices="$(say -v '?' | awk '/en_(US|GB|AU)/{print $1}' | grep -xE 'Samantha|Daniel|Alex|Karen|Fred|Kathy' | sort -u | head -2 | tr '\n' ' ')"
    set -- $voices; [ $# -eq 2 ] || die "needs two English voices, found: $voices"
    say -v "$1" -o src.aiff "The lookout signalled the three master from Smyrna, Trieste and Naples. The harbour pilot put off at once, and rounding the castle got on board the vessel between the cape and the island. The crowd on the quay had already gathered." || die "say failed"
    say -v "$2" -o ref.aiff "The boat went slowly past the harbour wall while the evening bells were ringing in the town. Nobody on the pier could tell how long the crossing had taken, or why the lamps were still dark so late in the year." || die "say failed"
    for f in src ref; do afconvert -f WAVE -d LEI16@44100 -c 1 $f.aiff $f-full.wav || die "afconvert failed"; done
    "$VPY" - <<'PY' || die "clips failed"
import wave
for f in ("src", "ref"):
    r = wave.open(f + "-full.wav"); b = r.readframes(441000); b += b"\0" * (882000 - len(b))
    o = wave.open(f + "10.wav", "wb"); o.setnchannels(1); o.setsampwidth(2); o.setframerate(44100); o.writeframes(b); o.close()
    print(f, "full length %.1f s" % (r.getnframes() / 44100))
PY
    put "clips: 10 s source ($1), 10 s reference ($2)"
    put "prep ok, free disk $(free_gb) GB"; exit 0
fi

for f in "$LLM" "$WT" src10.wav ref10.wav; do [ -s "$f" ] || die "missing $f: run prep first"; done
put "ail-llm ${BIN:-$(git -C Ail-LLM rev-parse --short HEAD)}; $("$VPY" -c 'import torch; print("torch", torch.__version__, "mps", torch.backends.mps.is_available())')"
PARTS="${PARTS:-gpu cpu torch}"; LAST="$W/last"; mkdir -p "$LAST"
for p in $PARTS; do case "$p" in gpu|cpu|torch) ;; *) die "PARTS takes gpu, cpu and torch, not $p";; esac; done
put "parts: $PARTS; load before: $(sysctl -n vm.loadavg)"
part() { # name: whether PARTS has it; stops the job where the disk is too full to start it
    case " $PARTS " in *" $1 "*) ;; *) return 1;; esac
    [ "$(free_gb)" -ge 10 ] || die "under 10 GB free disk ($(free_gb) GB) before part $1; nothing of it was run"
}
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
    case "$why" in *disk*) put "- $label: not counted"; die "$why ($(free_gb) GB) during $label";; esac
    if [ -n "$why" ] || [ $rc != 0 ]; then put "- $label: FAILED (${why:-exit $rc})"; tail -5 "$lf" | tee -a "$OUT"; return 1; fi
    put "- $label: $(awk '/ real /{print $1}' "$lf" | tail -1) s wall, max RSS $(awk '/maximum resident/{print int($1/1048576)}' "$lf") MB, footprint $(awk '/peak memory footprint/{print int($1/1048576)}' "$lf") MB"
}
ours() { # name log-label extra args...
    local n="$1" l="$2"; shift 2
    SV_PROF=1 timed "$l" 900 "$RES/$n.log" "$LLM" seedvc convert "$WT" src10.wav ref10.wav "$RES/$n.wav" --steps 30 "$@" || return 1
    cp "$RES/$n.wav" "$LAST/$n.wav"
    put "    $(grep -E '^(load|resample|content|mel|speaker|pitch|regulator|diffusion|vocoder|total) [0-9]|^seedvc|^vocoder on' "$RES/$n.log" | tr '\n' ';')"
}
run_gpu() {
    put ""; put "## ail-llm, diffusion and vocoder on the GPU (--gpu; the other stages on the CPU)"
    # Needs the binary of dense/after-557.patch, which holds both kinds of product. SV_GPU_W=f32 is PR 557's path:
    # std.gpu.conv's product, with 64 x 64 tiles as the vocoder has, or AIL's default ones.
    local r
    for r in 1 2; do
        AIL_GPU_CONV_TILE=64 SV_GPU_W=f32 ours gpu$r "f32 products, 64 tiles, run $r" --gpu
        SV_GPU_W=f32 ours gpustd$r "f32 products, AIL's default tiles, run $r" --gpu
        ours dense$r "std.gpu.dense, half-precision weights, run $r" --gpu
        SV_GPU_HALF=1 ours half$r "std.gpu.dense, half-precision weights and inputs, run $r" --gpu
    done
    SV_GPU_ATT=f32 ours gpuf32 "std.gpu.dense with single-precision attention" --gpu
}
run_cpu() {
    put ""; put "## ail-llm on the CPU"
    local r
    for r in 1 2; do ours ail$r "CPU run $r" || break; done
}
run_torch() {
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
    m = timed("load", real)(args)
    m[0].cfm.inference = timed("diffusion", m[0].cfm.inference)
    return m
I.load_models = load
sys.argv = ["vc_run.py", jobs]
vc_run.main()
PY
"$VPY" - "$W" "$RES" <<'PY'
import json, sys
w, r = sys.argv[1:3]
json.dump({"ref": w + "/ref10.wav", "steps": 30, "shift": 0, "checkpoint": None, "config": None,
           "chunks": [[w + "/src10.wav", r + "/torch1"], [w + "/src10.wav", r + "/torch2"]]}, open(r + "/jobs.json", "w"))
PY
put ""; put "## PyTorch on the Mac GPU (one process, the clip twice; the first warms the GPU up)"
if timed "engine vc_run.py, 2 conversions" 900 "$RES/torch.log" "$VPY" "$RES/drive.py" "$E" "$RES/jobs.json"; then
    # RTF is the worker's own figure: seconds per second of output, loading left out (10 s of output).
    grep -E '^STAGE|RTF' "$RES/torch.log" | sed 's/^/    /' | tee -a "$OUT"
    for r in 1 2; do cp "$RES/torch$r"/*.wav "$LAST/torch$r.wav"; done
fi
}
for p in $PARTS; do part "$p" && "run_$p"; done
put ""; put "load after: $(sysctl -n vm.loadavg)"
"$VPY" - "$LAST" 2>"$RES/corr.log" <<'PY' | tee -a "$OUT"
import sys, os, time, numpy as np, librosa
r = sys.argv[1]
f = {n: "%s/%s.wav" % (r, n) for n in ("torch1", "torch2", "ail1", "gpu1", "gpustd1", "dense1", "half1", "gpuf32")}
f = {n: p for n, p in f.items() if os.path.exists(p)}
print("compared: " + ", ".join("%s of %s" % (n, time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(p)))) for n, p in f.items()))
y = {k: librosa.load(p, sr=44100)[0][:430000] for k, p in f.items()}
m = {k: np.log(librosa.feature.melspectrogram(y=v, sr=44100, n_mels=128) + 1e-5).ravel() for k, v in y.items()}
for k in f:
    # torch2 is the engine with other noise: how far apart two good conversions are.
    if "torch1" in m and k != "torch1": print("log-mel correlation with torch1: %s %.4f" % (k, np.corrcoef(m[k], m["torch1"])[0, 1]))
# The same noise on both paths, so the waveforms must agree.
for k in ("gpu1", "gpustd1", "dense1", "half1", "gpuf32"):
    if k in y and "ail1" in y:
        a, b = y["ail1"], y[k]; print("waveform, %s against our CPU path: %.1f dB" % (k, 10 * np.log10((a ** 2).sum() / max(((a - b) ** 2).sum(), 1e-30))))
PY
put "done $(date -u), free disk $(free_gb) GB, results $RES"
