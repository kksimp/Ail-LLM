#!/usr/bin/env bash
# Lane ace-vae, Mac job: the music VAE on the GPU, std.gpu.conv's kernel (old) against the SIMD-group product with 16-bit
# weights (new, several tiles), decode of 30 s and 180 s, and the encoder on the GPU (it had none).
#   BIN=/path/to/ail-llm bash mac-vae.sh
# Needs mac-gpu-check's files (~/ail-train-work/mac-gpu-check: a dit-*/dump/dit_x0.bin and models/vae-BF16.gguf).
# Book: 8 cores, 3000 MB, 15 minutes, GPU, quiet. One process at a time. Downloads nothing; deletes only its own WAVs and
# latents. Stops under 10 GB free disk or with Discord open.
set -uo pipefail
W="$HOME/ail-train-work/mac-gpu-check"; B="${BIN:?set BIN}"; VAE="$W/models/vae-BF16.gguf"
D=""; for d in "$W"/dit-*/dump; do [ -f "$d/dit_x0.bin" ] && D="$d"; done
RES="$W/vae-simd-$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$RES"; OUT="$RES/result.md"
put() { echo "$*" | tee -a "$OUT"; }
die() { put "STOP: $*"; exit 1; }
for f in "$B" "$VAE" "$D/dit_x0.bin"; do [ -s "$f" ] || die "missing $f"; done
free_gb() { df -g "$HOME" | awk 'NR==2{print $4}'; }
ok() { [ "$(free_gb)" -ge 10 ] || die "under 10 GB free disk"; if pgrep -x Discord >/dev/null; then die "Discord is open"; fi; }
python3 - "$D/dit_x0.bin" "$RES" <<'PY'
import sys
b = open(sys.argv[1], 'rb').read()[12:]
open(sys.argv[2] + '/s30.vae', 'wb').write(b)
open(sys.argv[2] + '/s180.vae', 'wb').write(b * 6)
PY
put "# ace-vae, $(sysctl -n machdep.cpu.brand_string), GPU cores $(ioreg -rc AGXAccelerator 2>/dev/null | awk -F'= ' '/"gpu-core-count"/{print $2; exit}'), $(date -u), load $(sysctl -n vm.loadavg), binary $(shasum -a 256 "$B" | cut -c1-12)"
go() { # name knob args...
    local n="$1" k="$2"; shift 2; ok
    AIL_VAE_TIME=1 AIL_VAE_GPU_MM="$k" /usr/bin/time -l "$B" ace vae "$@" >"$RES/$n.log" 2>&1
    local rc=$?; [ $rc = 0 ] || put "- $n: exit $rc: $(tail -3 "$RES/$n.log")"
    put "| $n | $(grep -oE 'load [0-9]+ ms \| (decode|encode) .* in [0-9]+ ms' "$RES/$n.log" | sed -E 's/load ([0-9]+) ms.* in ([0-9]+) ms/\1 | \2/') | $(awk '/ real /{print $1}' "$RES/$n.log") | $(awk '/peak memory footprint/{print int($1/1048576)}' "$RES/$n.log") |"
    grep -iE 'error|failed|not compile' "$RES/$n.log" | head -3 | tee -a "$OUT"
}
dec() { go "$1" "$2" decode "$VAE" "$RES/s$3.vae" "$RES/$1.wav" --format wav32 --chunk 256 --overlap 32 --gpu; }
enc() { go "$1" "$2" encode "$VAE" "$RES/d30-conv-1.wav" "$RES/$1.lat" --chunk 256 --overlap 32 ${3:-}; }
snr() { python3 - "$RES" "$@" <<'PY' | tee -a "$OUT"
import sys, array, math, os
res, ref, names = sys.argv[1], sys.argv[2], sys.argv[3:]
def load(n):
    b = open(os.path.join(res, n), 'rb').read()
    if n.endswith('.wav'): b = b[b.index(b'data') + 8:]
    return array.array('f', b[:len(b) // 4 * 4])
r = load(ref)
t = sum(v * v for v in r)
for n in names:
    if os.path.exists(os.path.join(res, n)):
        x = load(n)
        e = sum((p - q) ** 2 for p, q in zip(x, r))
        print('- %s against %s: %.1f dB%s' % (n, ref, 10 * math.log10(t / max(e, 1e-30)), '' if len(x) == len(r) else ' (LENGTHS DIFFER)'))
PY
}
H="| run | load ms | run ms | wall s | footprint MB |"
put ""; put "## Decode 30 s, every tile in turn"; put "$H"; put "|---|---|---|---|---|"
for r in 1 2 3; do for k in conv 64x64 64x64pf 64x128 64x128pf 32x128 32x128pf 32x64; do dec "d30-$k-$r" "$k" 30; done; done
snr d30-conv-1.wav d30-64x64-1.wav d30-64x64pf-1.wav d30-64x128-1.wav d30-32x128-1.wav d30-32x64-1.wav
best=$(for k in 64x64 64x64pf 64x128 64x128pf 32x128 32x128pf 32x64; do
    echo "$(grep -ohE 'in [0-9]+ ms \| wrote' "$RES"/d30-$k-[123].log | awk '{print $2}' | sort -n | sed -n 2p) $k"; done | sort -n | awk 'NF==2{print $2; exit}')
put ""; put "## Decode 180 s, old and the fastest tile ($best)"; put "$H"; put "|---|---|---|---|---|"
for r in 1 2; do dec "d180-conv-$r" conv 180; dec "d180-$best-$r" "$best" 180; done
snr d180-conv-1.wav "d180-$best-1.wav"
put ""; put "## Encode 30 s: the CPU, std.gpu.conv, and $best"; put "$H"; put "|---|---|---|---|---|"
enc e30-cpu conv
for r in 1 2 3; do enc "e30-conv-$r" conv --gpu; enc "e30-$best-$r" "$best" --gpu; done
snr e30-cpu.lat e30-conv-1.lat "e30-$best-1.lat"
rm -f "${RES:?}"/*.wav "${RES:?}"/*.vae "${RES:?}"/*.lat
put "done $(date -u), load $(sysctl -n vm.loadavg), free disk $(free_gb) GB, results $RES"
