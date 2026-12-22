#!/usr/bin/env bash
# Lane seedvc-voc, Mac job: the voice converter's vocoder on the Mac GPU, ail-llm (std.gpu) against the engine's own
# PyTorch on MPS (vc_run.py's 96-frame pieces, 12 of context), and ail-llm on the CPU. One 10 s clip of synthetic
# tones made here: no recording of anyone, no download, nothing deleted.
#   bash mac-voc-gpu.sh prep    builds ail-llm (or takes BIN=path), makes the weights and the reference, runs the kernel's test.
#   bash mac-voc-gpu.sh time    times the three, two runs each. Needs the Mac quiet, and the GPU.
# Stops under 10 GB free disk; a run over 6000 MB or past its limit is stopped (this job's own process only).
# Everything is under ~/ail-train-work/seedvc-voc-gpu.
set -uo pipefail
SHA="${SHA:-25b95f41dc8763f05f36a1e5a14503f53d864f8d}"
PART="${1:-}"
case "$PART" in prep|time) ;; *) echo "usage: bash mac-voc-gpu.sh prep|time"; exit 2;; esac
music="$HOME/Documents/Projects/music"
[ -d "$music/engine" ] || music="/Volumes/MacApkDrive/MovedFromMac/Users/macintosh/Documents/Projects/music"
E="$music/engine"; VPY="$E/.venv-vc/bin/python"
W="$HOME/ail-train-work/seedvc-voc-gpu"; mkdir -p "$W/dump"; cd "$W" || exit 1
RES="$W/results-$PART-$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$RES"
OUT="$RES/result.md"
put() { echo "$*" | tee -a "$OUT"; }
die() { put "STOP: $*"; exit 1; }
free_gb() { df -g "$HOME" | awk 'NR==2{print $4}'; }
[ -x "$VPY" ] || die "no $VPY"
[ "$(free_gb)" -ge 10 ] || die "under 10 GB free disk ($(free_gb) GB)"
if pgrep -x Discord >/dev/null; then die "Discord is open: no heavy work now, run this later"; fi
export HF_HUB_OFFLINE=1
LLM="${BIN:-$W/Ail-LLM/build/ail-llm}"
put "# vocoder on the GPU, $PART, $(sysctl -n machdep.cpu.brand_string), $(($(sysctl -n hw.memsize) / 1073741824)) GB, $(date -u)"
# guarded LABEL LIMIT_S LOG cmd...
guarded() {
    local label="$1" limit="$2" lf="$3" t0=$SECONDS r why="" pid rc; shift 3
    /usr/bin/time -l "$@" >"$lf" 2>&1 &
    pid=$!
    while kill -0 $pid 2>/dev/null; do
        sleep 1
        r=$(ps -axo ppid=,rss= | awk -v p=$pid '$1 == p {s += $2} END {print int(s / 1024)}')
        [ "${r:-0}" -gt 6000 ] && why="over 6000 MB"
        [ "$(free_gb)" -lt 10 ] && why="the disk went under 10 GB"
        [ $((SECONDS - t0)) -gt "$limit" ] && why="past $limit s"
        if [ -n "$why" ]; then pkill -P $pid; break; fi
    done
    wait $pid; rc=$?
    if [ -n "$why" ] || [ $rc != 0 ]; then put "- $label: FAILED (${why:-exit $rc})"; tail -8 "$lf" | sed 's/^/    /' | tee -a "$OUT"; return 1; fi
    put "- $label: ok, max RSS $(awk '/maximum resident/{print int($1/1048576)}' "$lf") MB, footprint $(awk '/peak memory footprint/{print int($1/1048576)}' "$lf") MB"
}
# voc.py ref: the weights as one safetensors file, the clip's mels, and PyTorch's float32 waveforms on the CPU.
# voc.py mps: the pieces on the Mac GPU three times (the first warms it up).
cat >"$W/voc.py" <<'PY'
import os, sys, time
eng, w, mode = sys.argv[1:4]
sv = eng + "/seed-vc"
os.chdir(sv); os.environ["HF_HUB_CACHE"] = os.path.abspath("./checkpoints/hf_cache"); sys.path.insert(0, sv)
import numpy as np, torch
from modules.bigvgan import bigvgan
from modules.audio import mel_spectrogram
t0 = time.time()
bv = bigvgan.BigVGAN.from_pretrained("nvidia/bigvgan_v2_44khz_128band_512x", use_cuda_kernel=False)
bv.remove_weight_norm(); bv = bv.eval()
def pieces(mel, size=96, ov=12, hop=512):
    T = mel.size(-1); outs = []
    for a in range(0, T, size):
        b = min(T, a + size); lo, hi = max(0, a - ov), min(T, b + ov)
        outs.append(bv(mel[..., lo:hi])[..., (a - lo) * hop:(b - lo) * hop].cpu())
    return torch.cat(outs, -1)
with torch.no_grad():
    if mode == "ref":
        from safetensors.torch import save_file
        save_file({"voc." + k: v.detach().float().contiguous().clone() for k, v in bv.state_dict().items()}, w + "/voc.safetensors")
        n = 440832; t = np.arange(n) / 44100
        ph = 2 * np.pi * np.cumsum(220 * 2 ** (np.sin(np.pi * t) * 0.5)) / 44100
        x = sum(np.sin(k * ph) / k for k in range(1, 12)) * 0.2 + np.random.default_rng(0).standard_normal(n) * 0.01
        mel = mel_spectrogram(torch.tensor(x, dtype=torch.float32)[None], 2048, 128, 44100, 512, 2048, 0, None, center=False)
        mel.numpy().astype(np.float32).tofile(w + "/dump/vc_mel.f32")
        bv(mel).numpy().astype(np.float32).tofile(w + "/dump/wav.f32")
        pieces(mel).numpy().astype(np.float32).tofile(w + "/dump/wav_pieces.f32")
        print("mels", tuple(mel.shape), "torch", torch.__version__)
    else:
        bv = bv.to("mps"); print("load %.2f s" % (time.time() - t0))
        mel = torch.tensor(np.fromfile(w + "/dump/vc_mel.f32", np.float32).reshape(1, 128, -1)).to("mps")
        want = np.fromfile(w + "/dump/wav_pieces.f32", np.float32)
        for r in range(3):
            torch.mps.synchronize(); t = time.time(); y = pieces(mel); torch.mps.synchronize()
            print("pieces on MPS: %.0f ms" % ((time.time() - t) * 1000))
        y = y.numpy().ravel()
        print("SNR %.1f dB, driver memory %d MB" % (10 * np.log10((want ** 2).sum() / ((want - y) ** 2).sum()), torch.mps.driver_allocated_memory() / 1e6))
PY
if [ "$PART" = prep ]; then
    if [ -z "${BIN:-}" ]; then
        [ -d Ail-LLM/.git ] || git clone -q https://github.com/kksimp/Ail-LLM || die "clone failed"
        { git -C Ail-LLM fetch -q origin claude/project-thread-8it23x && git -C Ail-LLM checkout -q -f --detach "$SHA"; } || die "checkout $SHA failed"
        (cd Ail-LLM && env -u AIL AIL_FIX=0 ./run.sh build) >"$RES/build.log" 2>&1 || { grep -A6 error "$RES/build.log" | head -30; die "build failed"; }
        (cd Ail-LLM && AIL_FIX=0 ./.ail-src/ail test --filter sv_act_gpu src/main.ail) >"$RES/test.log" 2>&1
        put "kernel test on Metal: $(tail -1 "$RES/test.log")"
    fi
    guarded "weights and reference (PyTorch, CPU)" 900 "$RES/ref.log" "$VPY" "$W/voc.py" "$E" "$W" ref || exit 1
    put "$(grep mels "$RES/ref.log")"
    put "prep ok, free disk $(free_gb) GB"; exit 0
fi
for f in "$LLM" voc.safetensors dump/vc_mel.f32 dump/wav.f32 dump/wav_pieces.f32; do [ -s "$f" ] || die "missing $f: run prep first"; done
put "load before: $(sysctl -n vm.loadavg)"
show() { grep -vE '^ +[0-9]|^stage|^$' "$1" | sed 's/^/    /' | tee -a "$OUT"; }
put ""; put "## ail-llm on the GPU (two processes, each clip twice in each)"
for r in 1 2; do
    SV_PROF=1 SV_GPU_ONLY=1 guarded "GPU run $r" 300 "$RES/gpu$r.log" "$LLM" seedvc voc voc.safetensors dump --gpu && show "$RES/gpu$r.log"
done
put ""; put "## PyTorch on the GPU (MPS), the engine's pieces"
for r in 1 2; do guarded "MPS run $r" 300 "$RES/mps$r.log" "$VPY" "$W/voc.py" "$E" "$W" mps && show "$RES/mps$r.log"; done
put ""; put "## ail-llm on the CPU"
guarded "CPU run" 600 "$RES/cpu.log" "$LLM" seedvc voc voc.safetensors dump && show "$RES/cpu.log"
put ""; put "load after: $(sysctl -n vm.loadavg)"
put "done $(date -u), free disk $(free_gb) GB, results $RES"
