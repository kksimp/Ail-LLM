#!/usr/bin/env bash
# Lane seedvc-cfm, Mac job 4: (1) attention kernels and products joined with their neighbours (SV_GPU_FUSE), a diffusion pass
# timed job by job; (2) whole conversions with three of them.
#   BIN=/path/to/ail-llm bash mac-att.sh
# Needs mac-vc.sh prep's files in ~/ail-train-work/seedvc-mac. One process at a time, under 2 GB. Downloads and deletes nothing;
# stops under 10 GB free disk or with Discord open.
set -uo pipefail
W="$HOME/ail-train-work/seedvc-mac"
B="${BIN:?set BIN}"; WT="$W/seedvc.safetensors"
RES="$W/results-att-$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$RES" && cd "$W" || exit 1
OUT="$RES/result.md"
put() { echo "$*" | tee -a "$OUT"; }
die() { put "STOP: $*"; exit 1; }
free_gb() { df -g "$HOME" | awk 'NR==2{print $4}'; }
ok() { [ "$(free_gb)" -ge 10 ] || die "under 10 GB free disk"; if pgrep -x Discord >/dev/null; then die "Discord is open"; fi; }
music="$HOME/Documents/Projects/music"; [ -d "$music/engine" ] || music="/Volumes/MacApkDrive/MovedFromMac/Users/macintosh/Documents/Projects/music"
VPY="$music/engine/.venv-vc/bin/python"
for f in "$B" "$WT" src10.wav ref10.wav "$VPY"; do [ -s "$f" ] || die "missing $f"; done
ok; put "# seedvc-cfm sweep, $(sysctl -n machdep.cpu.brand_string), GPU cores $(ioreg -rc AGXAccelerator 2>/dev/null | awk -F'= ' '/"gpu-core-count"/{print $2; exit}'), $(date -u), load $(sysctl -n vm.loadavg), binary $(shasum -a 256 "$B" | cut -c1-12)"
go() { # name steps
    ok; /usr/bin/time -l "$B" seedvc convert "$WT" src10.wav ref10.wav "$RES/$1.wav" --steps "$2" --gpu >"$RES/$1.log" 2>&1 </dev/null
    local rc=$?; [ $rc = 0 ] || put "- $1: exit $rc: $(tail -3 "$RES/$1.log")"
}
cmpw() { # a WAV against another: dB of the waveform, correlation of the log mels
    "$VPY" - "$RES/$1.wav" "$RES/$2.wav" 2>/dev/null <<'PY'
import sys, numpy as np, librosa
a, b = (librosa.load(p, sr=None)[0] for p in sys.argv[1:3])
if np.array_equal(a, b): print("same samples"); sys.exit()
m = lambda y: np.log(librosa.feature.melspectrogram(y=y, sr=44100, n_mels=128) + 1e-5).ravel()
print("%.1f dB, mel corr %.5f" % (10 * np.log10((a ** 2).sum() / ((a - b) ** 2).sum()), np.corrcoef(m(a), m(b))[0, 1]))
PY
}
one() { # name knob: a line of the pass and of each kind of job, in ms
    put "| $1 | $2 | $(awk '/a pass of/{for(i=1;i<=NF;i++) if($i=="us"){print int($(i-1)/1000+.5); exit}}' "$RES/$1.log") | $(for k in attention qkv turn 'w1 w3' swiglu w2 wo skip norm; do awk -v k="  $k:" 'BEGIN{v="-"} index($0,k)==1{for(i=1;i<=NF;i++) if($i=="us,"){v=sprintf("%.1f",$(i-1)/1000)}} END{printf "%s | ", v}' "$RES/$1.log"; done)$(cmpw base "$1") |"
    grep -iE 'CPU does|runs on the CPU|error|deadlock' "$RES/$1.log" | head -4 | tee -a "$OUT"
}
put ""; put "## One pass (2 x 1,722 frames), ms: the whole, then each kind of job alone"
put "| name | SV_GPU_FUSE | pass | attention | qkv | turn | w1 w3 | swiglu | w2 | wo | skip | norm | WAV against base (2 steps) |"; put "|---|---|---|---|---|---|---|---|---|---|---|---|---|"
export SV_PROF=gpu
while read -r n v; do
    [ -n "$n" ] || continue
    export SV_GPU_FUSE="$v"; go "$n" 2; one "$n" "$v"
done <<'LIST'
base 0
glu glu
a14 att t1 b4
a12 att t1 b2
a22 att t2 b2
a24 att t2 b4
a32 att t3 b2
a34 att t3 b4
a42 att t4 b2
a24v att t2 b4 vh
a24q att t2 b4 qh
g24 att glu t2 b4
g34 att glu t3 b4
g24x att glu t2 b4 xh
g24xq att glu t2 b4 xh qh
g34xq att glu t3 b4 xh qh
base2 0
LIST
put ""; put "## Whole conversions, 30 steps"
export SV_PROF=1
for r in 1 2 3; do for k in full0 full24 full24x; do
    case $k in full0) v=0;; full24) v="att glu t2 b4";; *) v="att glu t2 b4 xh qh";; esac
    n="$k-$r"; export SV_GPU_FUSE="$v"; go "$n" 30
    put "- $n ($v): $(awk '/ real /{print $1}' "$RES/$n.log" | tail -1) s wall, footprint $(awk '/peak memory footprint/{print int($1/1048576)}' "$RES/$n.log") MB; $(grep -E '^(diffusion|total)' "$RES/$n.log" | tr '\n' ';') against full0-1: $(cmpw full0-1 "$n")"
done; done
put "done $(date -u), load $(sysctl -n vm.loadavg), free disk $(free_gb) GB, results $RES"
