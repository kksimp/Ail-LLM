#!/usr/bin/env bash
# Mac job: the music VAE's encoder over packed weights, in windows that fit the cache, against main. One process at a time.
#   bash mac-enc.sh        (this folder's ail-llm-enc-*-macos.xz and ../fused/ail-llm-main-*-macos.xz)
# Needs what earlier jobs left in ~/ail-train-work/mac-gpu-check: a dit-*/dump/dit_x0.bin and models/vae-BF16.gguf.
# Book: 4 cores, 2000 MB, 6 minutes, GPU, quiet. Downloads nothing, deletes nothing: it leaves about 180 MB in its results
# folder, named on the last line. Stops under 10 GB free disk or with Discord open.
set -uo pipefail
D="$(cd "$(dirname "$0")" && pwd)"; G="$HOME/ail-train-work/mac-gpu-check"
VAE="$G/models/vae-BF16.gguf"; X=""; for d in "$G"/dit-*/dump; do [ -f "$d/dit_x0.bin" ] && X="$d/dit_x0.bin"; done
RES="$HOME/ail-train-work/vae-enc/$(date -u +%Y%m%dT%H%M%SZ)"; mkdir -p "$RES"; OUT="$RES/result.md"
put() { echo "$*" | tee -a "$OUT"; }
die() { put "STOP: $*"; exit 1; }
ok() { [ "$(df -g "$HOME" | awk 'NR==2{print $4}')" -ge 10 ] || die "under 10 GB free disk"; if pgrep -x Discord >/dev/null; then die "Discord is open"; fi; }
ok
for f in "$VAE" "$X"; do [ -s "$f" ] || die "missing $f"; done
N="$RES/new"; O="$RES/old"
xz -dc "$D"/ail-llm-enc-*-macos.xz >"$N" && xz -dc "$D"/../fused/ail-llm-main-*-macos.xz >"$O" || die "cannot unpack"
chmod +x "$N" "$O"
python3 - "$X" "$RES" <<'P'
import sys
b = open(sys.argv[1], 'rb').read()[12:]
open(sys.argv[2] + '/s30.vae', 'wb').write(b)
P
put "# $(sysctl -n machdep.cpu.brand_string), $(date -u), load $(sysctl -n vm.loadavg), $(ls "$D" | grep xz)"
"$O" ace vae decode "$VAE" "$RES/s30.vae" "$RES/a30.wav" --format wav32 --chunk 256 --overlap 32 --gpu >"$RES/decode.log" 2>&1 || die "decode: $(tail -3 "$RES/decode.log")"
enc() { # run knob slice binary
    ok; local n="$1-$R" l; l="$RES/$n.log"
    AIL_VAE_TIME=1 AIL_VAE_GPU_MM="$2" AIL_VAE_GPU_SLICE="$3" /usr/bin/time -l "$4" ace vae encode "$VAE" "$RES/a30.wav" "$RES/$1.lat" --chunk 256 --overlap 32 --gpu >"$l" 2>&1
    local rc=$?; [ $rc = 0 ] || put "- $n: exit $rc: $(tail -3 "$l")"
    put "| $1 | $R | $(grep -oE 'load [0-9]+ ms \| encode .* in [0-9]+ ms' "$l" | sed -E 's/load ([0-9]+) ms.* in ([0-9]+) ms/\1 | \2/') | $(awk '/ real /{print $1}' "$l") | $(awk '/peak memory footprint/{print int($1/1048576)}' "$l") |"
    grep -iE 'error|failed|not compile' "$l" | head -3 | tee -a "$OUT"
}
put ""; put "## Encoder, 30 s"; put "| run | round | load ms | encode ms | wall s | footprint MB |"; put "|---|---|---|---|---|---|"
for R in 1 2 3; do
    enc main "" 4000000 "$O"; enc whole packed 0 "$N"; enc s1 packed 1000000 "$N"; enc s2 packed 2000000 "$N"; enc s4 packed 4000000 "$N"; enc s8 packed 8000000 "$N"
    enc s4-3x6 "packed 3x6" 4000000 "$N"; enc s4-pan0 "packed pan0" 4000000 "$N"; enc s4-pan4 "packed pan4" 4000000 "$N"
done
put ""
python3 - "$RES" <<'P' | tee -a "$OUT"
import sys, array, math, os
def load(n):
    a = array.array('f'); a.frombytes(open(os.path.join(sys.argv[1], n), 'rb').read()); return a
r = load('main.lat'); t = sum(v * v for v in r)
for f in sorted(os.listdir(sys.argv[1])):
    if f.endswith('.lat') and f != 'main.lat':
        x = load(f); e = sum((p - q) ** 2 for p, q in zip(x, r))
        print('- %s against main: %.1f dB%s' % (f, 10 * math.log10(t / max(e, 1e-30)), '' if len(x) == len(r) else ' (LENGTHS DIFFER)'))
P
put "done $(date -u), load $(sysctl -n vm.loadavg), results $RES"
