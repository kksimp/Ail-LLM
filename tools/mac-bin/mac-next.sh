#!/usr/bin/env bash
# Lane seedvc-cfm, Mac job: where the voice converter's GPU time goes, and its speech encoder on the GPU.
#   BIN=/path/to/ail-llm bash mac-next.sh        (after mac-vc.sh prep, which made the weights file and the two clips)
# 1. The device time of each kind of job of a diffusion pass, with other tiles for the products and other attention shapes.
# 2. Whole conversions of 30 steps, the speech encoder on the CPU (before) and on the GPU (after), in turn, 3 rounds.
# One process at a time, under 2 GB each. Downloads nothing, deletes nothing; stops under 10 GB free disk or with Discord open.
set -uo pipefail
W="$HOME/ail-train-work/seedvc-mac"; cd "$W" || exit 1
B="${BIN:?set BIN}"; WT="$W/seedvc.safetensors"
RES="$W/results-next-$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$RES"; OUT="$RES/result.md"
put() { echo "$*" | tee -a "$OUT"; }
die() { put "STOP: $*"; exit 1; }
free_gb() { df -g "$HOME" | awk 'NR==2{print $4}'; }
ok() { [ "$(free_gb)" -ge 10 ] || die "under 10 GB free disk"; if pgrep -x Discord >/dev/null; then die "Discord is open"; fi; }
for f in "$B" "$WT" src10.wav ref10.wav last/ail1.wav; do [ -s "$f" ] || die "missing $f"; done
ok; put "# seedvc-cfm next, $(sysctl -n machdep.cpu.brand_string), $(date -u), load $(sysctl -n vm.loadavg), binary $(shasum -a 256 "$B" | cut -c1-12)"
go() { # name steps: one conversion with the environment it is called with
    ok; /usr/bin/time -l "$B" seedvc convert "$WT" src10.wav ref10.wav "$RES/$1.wav" --steps "$2" --gpu >"$RES/$1.log" 2>&1
    local rc=$?; [ $rc = 0 ] || put "- $1: exit $rc: $(tail -3 "$RES/$1.log")"
}
put ""; put "## Kinds of job, one pass (2 x 1,722 frames)"
prof() { local n="$1"; shift; put ""; put "### $n ($*)"; env SV_PROF=gpu "$@" bash -c "$(declare -f go put ok die free_gb); B='$B' WT='$WT' RES='$RES' OUT='$OUT'; go $n 4"
    grep -E '^seedvc|^  [a-z]|^content' "$RES/$n.log" | tee -a "$OUT"; }
prof base SV_GPU_CHECK=1
prof su "SV_DIT_TILE=32 64 su"
prof t6464 "SV_DIT_TILE=64 64"
prof t6464su "SV_DIT_TILE=64 64 su"
prof t6432su "SV_DIT_TILE=64 32 su"
prof fl32 "AIL_GPU_FLASH_MX=32 1 8 kf qt"
prof fl32qh "AIL_GPU_FLASH_MX=32 1 4 nopf qh"
prof fl16nopf "AIL_GPU_FLASH_MX=16 1 8 kf qt nopf"
prof fl32t2 "AIL_GPU_FLASH_MX=32 2 4 kf qt nopf"
prof base2 A=1
put ""; put "## Whole conversions, 30 steps"
for r in 1 2 3; do
    for k in before after; do
        n="$k$r"; if [ $k = before ]; then export SV_GPU_FAIL=content; else unset SV_GPU_FAIL; fi
        SV_PROF=1 go "$n" 30
        put "- $n: $(awk '/ real /{print $1}' "$RES/$n.log" | tail -1) s wall, footprint $(awk '/peak memory footprint/{print int($1/1048576)}' "$RES/$n.log") MB; $(grep -E '^(load|content|pitch|diffusion|vocoder|total)' "$RES/$n.log" | tr '\n' ';')"
    done
done
unset SV_GPU_FAIL
python3 - "$RES" "$W/last/ail1.wav" <<'P' | tee -a "$OUT"
# 16-bit or float WAVs against the CPU path's and, for the profiled runs (4 steps), against `base`'s.
import sys, os, struct, array, math
def rd(p):
    b = open(p, "rb").read(); at = 12
    while at < len(b):
        i, n = b[at:at+4], struct.unpack("<I", b[at+4:at+8])[0]
        if i == b"fmt ": f = struct.unpack("<HHIIHH", b[at+8:at+24])
        if i == b"data": d = b[at+8:at+8+n]; break
        at += 8 + n + n % 2
    a = array.array("f" if f[0] == 3 else "h"); a.frombytes(d[:len(d) // a.itemsize * a.itemsize])
    return a if f[0] == 3 else [v / 32768 for v in a]
def snr(a, b):
    s = sum(x * x for x in a); e = sum((x - y) ** 2 for x, y in zip(a, b)); return 10 * math.log10(s / e) if e else float("inf")
R, cpu = sys.argv[1], rd(sys.argv[2]); g = lambda n: os.path.join(R, n + ".wav")
for n in ("before1", "after1"):
    if os.path.exists(g(n)): print("waveform, %s against the CPU path: %.1f dB" % (n, snr(cpu, rd(g(n)))))
if os.path.exists(g("base")):
    b = rd(g("base"))
    for n in "su t6464 t6464su t6432su fl32 fl32qh fl16nopf fl32t2 base2".split():
        if os.path.exists(g(n)): print("4 steps, %s against base: %.1f dB" % (n, snr(b, rd(g(n)))))
P
put "done $(date -u), load $(sysctl -n vm.loadavg), free disk $(free_gb) GB, results $RES"
