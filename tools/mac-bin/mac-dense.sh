#!/usr/bin/env bash
# Lane seedvc-cfm, Mac job 2: the voice converter's diffusion on std.gpu.dense's half-precision products against the
# single-precision ones of PR 557, same clip, 30 steps, one binary. Needs mac-vc.sh's prep (weights file and clips), the Mac
# quiet, and the GPU. Deletes nothing.
#   BIN=/path/to/ail-llm bash mac-dense.sh        (BIN: cross-built from the commit in after-557.patch)
set -uo pipefail
W="$HOME/ail-train-work/seedvc-mac"; cd "$W" || { echo "no $W: run mac-vc.sh prep first"; exit 1; }
RES="$W/results-dense-$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$RES"
OUT="$RES/result.md"
put() { echo "$*" | tee -a "$OUT"; }
die() { put "STOP: $*"; exit 1; }
free_gb() { df -g "$HOME" | awk 'NR==2{print $4}'; }
LLM="${BIN:-}"; WT="$W/seedvc.safetensors"
for f in "$LLM" "$WT" src10.wav ref10.wav; do [ -s "$f" ] || die "missing file: '$f'"; done
[ "$(free_gb)" -ge 10 ] || die "under 10 GB free disk ($(free_gb) GB)"
if pgrep -x Discord >/dev/null; then die "Discord is open: no heavy work now, run this later"; fi
put "# voice converter, dense products, $(sysctl -n machdep.cpu.brand_string), $(date -u)"
put "binary $LLM, $(shasum -a 256 "$LLM" | cut -c1-12); load before: $(sysctl -n vm.loadavg)"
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
ours() { # name log-label extra args...
    local n="$1" l="$2"; shift 2
    SV_PROF=1 timed "$l" 900 "$RES/$n.log" "$LLM" seedvc convert "$WT" src10.wav ref10.wav "$RES/$n.wav" --steps 30 "$@" || return 1
    put "    $(grep -E '^(load|resample|content|mel|speaker|pitch|regulator|diffusion|vocoder|total) [0-9]|^seedvc|^vocoder on' "$RES/$n.log" | tr '\n' ';')"
}
put ""
for r in 1 2; do
    SV_GPU_W=f32 ours f32_$r "f32 products, run $r" --gpu
    ours dense_$r "half-precision weights, run $r" --gpu
    SV_GPU_HALF=1 ours half_$r "half-precision weights and inputs, run $r" --gpu
done
VPY="$HOME/Documents/Projects/music/engine/.venv-vc/bin/python"
[ -x "$VPY" ] || VPY="/Volumes/MacApkDrive/MovedFromMac/Users/macintosh/Documents/Projects/music/engine/.venv-vc/bin/python"
put ""
"$VPY" - "$RES" 2>"$RES/corr.log" <<'PY' | tee -a "$OUT"
import sys, os, numpy as np
r = sys.argv[1]
def load(n):
    p = "%s/%s.wav" % (r, n)
    if not os.path.exists(p): return None
    # Single-precision samples (WAV format 3) after the data chunk's header.
    b = open(p, "rb").read(); i = b.index(b"data"); n = int.from_bytes(b[i + 4:i + 8], "little")
    return np.frombuffer(b[i + 8:i + 8 + n // 4 * 4], dtype="<f4").astype(float)
a = load("f32_1")
for n in ("f32_2", "dense_1", "half_1"):
    b = load(n)
    if a is not None and b is not None and len(a) == len(b):
        print("waveform, %s against f32_1: %.1f dB" % (n, 10 * np.log10((a ** 2).sum() / max(((a - b) ** 2).sum(), 1e-30))))
PY
put "load after: $(sysctl -n vm.loadavg)"; put "done $(date -u), free disk $(free_gb) GB, results $RES"
