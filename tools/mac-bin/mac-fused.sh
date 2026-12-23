#!/usr/bin/env bash
# Mac job: the music VAE's decoder and the voice converter's vocoder over packed weights, in windows that fit the cache,
# against main. One process at a time.
#   bash mac-fused.sh        (this folder: the two ail-llm-*-macos.xz)
# Needs what earlier jobs left: ~/ail-train-work/mac-gpu-check (a dit-*/dump/dit_x0.bin, models/vae-BF16.gguf) and
# ~/ail-train-work/seedvc-voc-gpu (voc.safetensors, dump/).
# Book: 4 cores, 3000 MB, 15 minutes, GPU, quiet. Downloads nothing, deletes nothing: it leaves about 250 MB of WAVs in its
# results folder, named on the last line. Stops under 10 GB free disk or with Discord open.
set -uo pipefail
D="$(cd "$(dirname "$0")" && pwd)"; G="$HOME/ail-train-work/mac-gpu-check"; V="$HOME/ail-train-work/seedvc-voc-gpu"
VAE="$G/models/vae-BF16.gguf"; X=""; for d in "$G"/dit-*/dump; do [ -f "$d/dit_x0.bin" ] && X="$d/dit_x0.bin"; done
RES="$HOME/ail-train-work/vae-fused/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$RES"; OUT="$RES/result.md"
put() { echo "$*" | tee -a "$OUT"; }
die() { put "STOP: $*"; exit 1; }
ok() { [ "$(df -g "$HOME" | awk 'NR==2{print $4}')" -ge 10 ] || die "under 10 GB free disk"; if pgrep -x Discord >/dev/null; then die "Discord is open"; fi; }
ok
for f in "$VAE" "$X" "$V/voc.safetensors" "$V/dump/vc_mel.f32" "$V/dump/wav.f32"; do [ -s "$f" ] || die "missing $f"; done
N="$RES/new"; O="$RES/old"; xz -dc "$D"/ail-llm-fuse-*-macos.xz >"$N" && xz -dc "$D"/ail-llm-main-*-macos.xz >"$O" || die "cannot unpack"
chmod +x "$N" "$O"
python3 - "$X" "$RES" <<'P'
import sys
b = open(sys.argv[1], 'rb').read()[12:]
open(sys.argv[2] + '/s30.vae', 'wb').write(b); open(sys.argv[2] + '/s180.vae', 'wb').write(b * 6)
P
put "# $(sysctl -n machdep.cpu.brand_string), $(date -u), load $(sysctl -n vm.loadavg), $(ls "$D" | grep xz | tr '\n' ' ')"
mb() { awk '/peak memory footprint/{print int($1/1048576)}' "$1"; }
vae() { # run knob slice seconds binary
    ok; local n="vae$4-$1-$R" l; l="$RES/$n.log"
    AIL_VAE_TIME=1 AIL_VAE_GPU_MM="$2" AIL_VAE_GPU_SLICE="$3" /usr/bin/time -l "$5" ace vae decode "$VAE" "$RES/s$4.vae" "$RES/vae$4-$1.wav" --format wav32 --chunk 256 --overlap 32 --gpu >"$l" 2>&1
    local rc=$?; [ $rc = 0 ] || put "- $n: exit $rc: $(tail -3 "$l")"
    put "| $1 | $R | $(grep -oE 'load [0-9]+ ms \| decode .* in [0-9]+ ms' "$l" | sed -E 's/load ([0-9]+) ms.* in ([0-9]+) ms/\1 | \2/') | $(awk '/ real /{print $1}' "$l") | $(mb "$l") |"
    grep -iE 'error|failed|not compile' "$l" | head -3 | tee -a "$OUT"
}
voc() { # run knob slice binary
    ok; local n="voc-$1-$R" l; l="$RES/$n.log"
    SV_GPU_MM="$2" SV_GPU_SLICE="$3" SV_GPU_ONLY=1 /usr/bin/time -l "$4" seedvc voc "$V/voc.safetensors" "$V/dump" --gpu >"$l" 2>&1
    local rc=$?; [ $rc = 0 ] || put "- $n: exit $rc: $(tail -3 "$l")"
    put "| $1 | $R | $(sed -nE 's/^vocoder on .* load ([0-9]+) ms/\1/p' "$l") | $(sed -nE 's/^wav on the GPU, .*: ([0-9]+) ms/\1/p' "$l" | tail -1) | $(sed -nE 's/^wav_pieces on the GPU, .*: ([0-9]+) ms/\1/p' "$l" | tail -1) | $(grep -oE 'SNR [0-9.]+ dB' "$l" | tr '\n' ' ') | $(mb "$l") |"
    grep -iE 'error|failed|not compile|runs on the CPU' "$l" | head -3 | tee -a "$OUT"
}
put ""; put "## Decoder, 30 s"; put "| run | round | load ms | decode ms | wall s | footprint MB |"; put "|---|---|---|---|---|---|"
for R in 1 2 3; do
    vae main "" 4000000 30 "$O"; vae whole packed 0 30 "$N"; vae s1 packed 1000000 30 "$N"; vae s2 packed 2000000 30 "$N"; vae s4 packed 4000000 30 "$N"; vae s8 packed 8000000 30 "$N"; vae s16 packed 16000000 30 "$N"
    vae s4-3x6 "packed 3x6" 4000000 30 "$N"; vae s4-pan0 "packed pan0" 4000000 30 "$N"; vae s4-pan4 "packed pan4" 4000000 30 "$N"
done
put ""; put "## Decoder, 180 s"; put "| run | round | load ms | decode ms | wall s | footprint MB |"; put "|---|---|---|---|---|---|"
for R in 1 2; do vae main "" 4000000 180 "$O"; vae s4 packed 4000000 180 "$N"; done
put ""; put "## Vocoder, 10 s clip"; put "| run | round | load ms | whole ms | pieces ms | against PyTorch | footprint MB |"; put "|---|---|---|---|---|---|---|"
for R in 1 2 3; do
    voc main "" 0 "$O"; voc poly mm 0 "$N"; voc whole packed 0 "$N"; voc s0.75 packed 750000 "$N"; voc s1.5 packed 1500000 "$N"; voc s3 packed 3000000 "$N"; voc s6 packed 6000000 "$N"
    voc s1.5-3x6 "packed 3x6" 1500000 "$N"; voc s1.5-pan0 "packed pan0" 1500000 "$N"; voc s1.5-pan4 "packed pan4" 1500000 "$N"
done
put ""; put "## Vocoder, each job alone (ms; the clip whole and in pieces, twice each)"
ok; SV_PROF=gpu SV_GPU_MM=packed SV_GPU_SLICE=0 SV_GPU_ONLY=1 "$N" seedvc voc "$V/voc.safetensors" "$V/dump" --gpu 2>&1 | awk '/^vocjob/{k=$4; for(i=5;i<=NF;i++) k=k" "$i; t[k]+=$2; n[k]++} END{for(k in t) printf "%.0f ms, %d jobs: %s\n", t[k]/1000, n[k], k}' | sort -rn | tee -a "$OUT"
put ""
python3 - "$RES" <<'P' | tee -a "$OUT"
import sys, array, math, os
def load(n):
    b = open(os.path.join(sys.argv[1], n), 'rb').read(); b = b[b.index(b'data') + 8:]
    return array.array('f', b[:len(b) // 4 * 4])
for s in ('30', '180'):
    r = load('vae%s-main.wav' % s); t = sum(v * v for v in r)
    for f in sorted(os.listdir(sys.argv[1])):
        if f.startswith('vae%s-' % s) and f.endswith('.wav') and '-main' not in f:
            x = load(f); e = sum((p - q) ** 2 for p, q in zip(x, r))
            print('- %s against main: %.1f dB%s' % (f, 10 * math.log10(t / max(e, 1e-30)), '' if len(x) == len(r) else ' (LENGTHS DIFFER)'))
P
put "done $(date -u), load $(sysctl -n vm.loadavg), results $RES"
