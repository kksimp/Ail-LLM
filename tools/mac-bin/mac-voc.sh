#!/usr/bin/env bash
# Mac job: the voice converter's vocoder on the GPU, main (old) against the SIMD-group product over 16-bit weights, the
# leaner activation and the faster load (new).
#   OLD=/path/to/old/ail-llm BIN=/path/to/new/ail-llm bash mac-voc.sh
# Needs what earlier jobs left: ~/ail-train-work/seedvc-voc-gpu (voc.safetensors, dump/) and ~/ail-train-work/seedvc-mac
# (seedvc.safetensors, src10.wav, ref10.wav). Book: 4 cores, 3000 MB, 12 minutes, GPU, quiet. One process at a time.
# Downloads nothing; deletes only the WAVs it made. Stops under 10 GB free disk or with Discord open.
set -uo pipefail
V="$HOME/ail-train-work/seedvc-voc-gpu"; W="$HOME/ail-train-work/seedvc-mac"; O="${OLD:?set OLD}"; B="${BIN:?set BIN}"
RES="$V/results-simd-$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$RES"; OUT="$RES/result.md"
put() { echo "$*" | tee -a "$OUT"; }
die() { put "STOP: $*"; exit 1; }
free_gb() { df -g "$HOME" | awk 'NR==2{print $4}'; }
ok() { [ "$(free_gb)" -ge 10 ] || die "under 10 GB free disk"; if pgrep -x Discord >/dev/null; then die "Discord is open"; fi; }
for f in "$O" "$B" "$V/voc.safetensors" "$V/dump/vc_mel.f32" "$W/seedvc.safetensors" "$W/src10.wav" "$W/ref10.wav"; do [ -s "$f" ] || die "missing $f"; done
ok; put "# vocoder, $(sysctl -n machdep.cpu.brand_string), GPU cores $(ioreg -rc AGXAccelerator 2>/dev/null | awk -F'= ' '/"gpu-core-count"/{print $2; exit}'), $(date -u), load $(sysctl -n vm.loadavg), old $(shasum -a 256 "$O" | cut -c1-12), new $(shasum -a 256 "$B" | cut -c1-12)"
voc() { # name binary knob: the load, the 10 s clip whole and in 96-frame pieces, twice each (the second is read)
    ok; SV_GPU_MM="$3" SV_GPU_ONLY=1 /usr/bin/time -l "$2" seedvc voc "$V/voc.safetensors" "$V/dump" --gpu >"$RES/$1.log" 2>&1
    local rc=$?; [ $rc = 0 ] || put "- $1: exit $rc: $(tail -3 "$RES/$1.log")"
    local l="$RES/$1.log"
    put "| $1 | $(sed -nE 's/^vocoder on .* load ([0-9]+) ms/\1/p' "$l") | $(sed -nE 's/^wav on the GPU, .*: ([0-9]+) ms/\1/p' "$l" | tail -1) | $(sed -nE 's/^wav_pieces on the GPU, .*: ([0-9]+) ms/\1/p' "$l" | tail -1) | $(grep -oE 'SNR [0-9.]+ dB' "$l" | tr '\n' ' ') | $(awk '/peak memory footprint/{print int($1/1048576)}' "$l") |"
    grep -iE 'not compile|runs on the CPU|error' "$l" | head -3 | tee -a "$OUT"
}
T="| run | load ms | whole clip ms | pieces ms | against PyTorch | footprint MB |"; L="|---|---|---|---|---|---|"
put ""; put "## The vocoder alone, 10 s clip: main, and the new code with std.gpu.conv and with each tile"; put "$T"; put "$L"
for r in 1 2 3; do
    voc "old-$r" "$O" ""
    for k in conv 96 96pf 64 64pf 96f32; do voc "$k-$r" "$B" "$k"; done
done
put ""; put "## Where the time goes (each job alone, ms; the clip whole and in pieces, twice each)"
for k in conv 96 64; do
    ok; put ""; put "### $k"
    SV_PROF=gpu SV_GPU_MM=$k SV_GPU_ONLY=1 "$B" seedvc voc "$V/voc.safetensors" "$V/dump" --gpu 2>&1 | awk '/^vocjob/{k=$4; for(i=5;i<=NF;i++) k=k" "$i; t[k]+=$2; n[k]++} END{for(k in t) printf "%.0f ms, %d jobs: %s\n", t[k]/1000, n[k], k}' | sort -rn | tee -a "$OUT"
done
best=$(for k in 96 96pf 64 64pf; do echo "$(for r in 1 2 3; do sed -nE 's/^wav on the GPU, .*: ([0-9]+) ms/\1/p' "$RES/$k-$r.log" | tail -1; done | sort -n | sed -n 2p) $k"; done | sort -n | awk 'NF==2{print $2; exit}')
put ""; put "## Whole conversions, 30 steps: main, and the new code with $best and pieces of 384 frames (new) or 96 (new96)"
for r in 1 2 3; do for k in old new new96; do
    ok; n="vc-$k$r"; b="$B"; [ $k = old ] && b="$O"; p=384; [ $k = new96 ] && p=96
    SV_PROF=1 SV_GPU_MM="$best" SV_GPU_PIECE=$p /usr/bin/time -l "$b" seedvc convert "$W/seedvc.safetensors" "$W/src10.wav" "$W/ref10.wav" "$RES/$n.wav" --steps 30 --gpu >"$RES/$n.log" 2>&1
    rc=$?; [ $rc = 0 ] || put "- $n: exit $rc: $(tail -3 "$RES/$n.log")"
    put "- $n: $(awk '/ real /{print $1}' "$RES/$n.log" | tail -1) s wall, footprint $(awk '/peak memory footprint/{print int($1/1048576)}' "$RES/$n.log") MB; $(grep -E '^(load|content|pitch|diffusion|vocoder|total)' "$RES/$n.log" | tr '\n' ';')"
done; done
python3 - "$RES" <<'P' | tee -a "$OUT"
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
g = lambda n: os.path.join(sys.argv[1], "vc-%s1.wav" % n)
if os.path.exists(g("old")):
    a = rd(g("old")); s = sum(x * x for x in a)
    for n in ("new", "new96"):
        if os.path.exists(g(n)):
            b = rd(g(n)); e = sum((x - y) ** 2 for x, y in zip(a, b))
            print("- waveform, %s against old: %.1f dB%s" % (n, 10 * math.log10(s / max(e, 1e-30)), "" if len(a) == len(b) else " (LENGTHS DIFFER)"))
P
rm -f "${RES:?}"/vc-*.wav
put "done $(date -u), load $(sysctl -n vm.loadavg), free disk $(free_gb) GB, results $RES"
