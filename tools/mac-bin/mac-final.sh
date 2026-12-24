#!/usr/bin/env bash
# Mac job: the defaults of the music VAE's decoder and encoder and the voice converter's vocoder, against main.
#   bash mac-final.sh        (this folder's ail-llm-final-*-macos.xz and ../fused/ail-llm-main-*-macos.xz)
# Needs what mac-fused.sh needs. Book: 4 cores, 3000 MB, 6 minutes, GPU, quiet. Downloads nothing, deletes nothing: each run
# writes over the last one's output, so it leaves 280 MB with the two programs, in the folder its last line names. Stops under
# 10 GB free disk or with Discord open.
set -uo pipefail
D="$(cd "$(dirname "$0")" && pwd)"; G="$HOME/ail-train-work/mac-gpu-check"; V="$HOME/ail-train-work/seedvc-voc-gpu"
VAE="$G/models/vae-BF16.gguf"; X=""; for d in "$G"/dit-*/dump; do [ -f "$d/dit_x0.bin" ] && X="$d/dit_x0.bin"; done
RES="$HOME/ail-train-work/vae-final/$(date -u +%Y%m%dT%H%M%SZ)"; mkdir -p "$RES"; OUT="$RES/result.md"
put() { echo "$*" | tee -a "$OUT"; }
die() { put "STOP: $*"; exit 1; }
ok() { [ "$(df -g "$HOME" | awk 'NR==2{print $4}')" -ge 10 ] || die "under 10 GB free disk"; if pgrep -x Discord >/dev/null; then die "Discord is open"; fi; }
ok
for f in "$VAE" "$X" "$V/voc.safetensors" "$V/dump/vc_mel.f32" "$V/dump/wav.f32"; do [ -s "$f" ] || die "missing $f"; done
N="$RES/new"; O="$RES/old"; xz -dc "$D"/ail-llm-final-*-macos.xz >"$N" && xz -dc "$D"/../fused/ail-llm-main-*-macos.xz >"$O" || die "cannot unpack"
chmod +x "$N" "$O"
python3 - "$X" "$RES" <<'P'
import sys
b = open(sys.argv[1], 'rb').read()[12:]
open(sys.argv[2] + '/s30.vae', 'wb').write(b); open(sys.argv[2] + '/s180.vae', 'wb').write(b * 6)
P
put "# $(sysctl -n machdep.cpu.brand_string), $(date -u), load $(sysctl -n vm.loadavg), $(ls "$D" | grep xz | tr '\n' ' ')"
mb() { awk '/peak memory footprint/{print int($1/1048576)}' "$1"; }
vae() { # run way seconds binary: decodes the latents, or encodes main's audio
    ok; local n="$2$3-$1-$R" l in out; l="$RES/$n.log"; in="$RES/s$3.vae"; out="$RES/a$3-$1.wav"
    [ "$2" = encode ] && in="$RES/a$3-main.wav" && out="$RES/l$3-$1.vae"
    AIL_VAE_TIME=1 /usr/bin/time -l "$4" ace vae "$2" "$VAE" "$in" "$out" $([ "$2" = decode ] && echo --format wav32) --chunk 256 --overlap 32 --gpu >"$l" 2>&1
    local rc=$?; [ $rc = 0 ] || put "- $n: exit $rc: $(tail -3 "$l")"
    put "| $2 $3 s | $1 | $R | $(grep -oE 'load [0-9]+ ms \| (de|en)code .* in [0-9]+ ms' "$l" | sed -E 's/load ([0-9]+) ms.* in ([0-9]+) ms/\1 | \2/') | $(awk '/ real /{print $1}' "$l") | $(mb "$l") |"
    grep -iE 'error|failed|not compile' "$l" | head -3 | tee -a "$OUT"
}
voc() { # run binary
    ok; local n="voc-$1-$R" l; l="$RES/$n.log"
    SV_GPU_ONLY=1 /usr/bin/time -l "$2" seedvc voc "$V/voc.safetensors" "$V/dump" --gpu >"$l" 2>&1
    local rc=$?; [ $rc = 0 ] || put "- $n: exit $rc: $(tail -3 "$l")"
    put "| $1 | $R | $(sed -nE 's/^vocoder on .* load ([0-9]+) ms/\1/p' "$l") | $(sed -nE 's/^wav on the GPU, .*: ([0-9]+) ms/\1/p' "$l" | tail -1) | $(sed -nE 's/^wav_pieces on the GPU, .*: ([0-9]+) ms/\1/p' "$l" | tail -1) | $(grep -oE 'SNR [0-9.]+ dB' "$l" | tr '\n' ' ') | $(mb "$l") |"
    grep -iE 'error|failed|not compile|runs on the CPU' "$l" | head -3 | tee -a "$OUT"
}
put ""; put "| | run | round | load ms | ms | wall s | footprint MB |"; put "|---|---|---|---|---|---|---|"
for R in 1 2 3; do for w in decode encode; do vae main $w 30 "$O"; vae new $w 30 "$N"; done; done
for R in 1 2; do for w in decode encode; do vae main $w 180 "$O"; vae new $w 180 "$N"; done; done
put ""; put "## Vocoder, 10 s clip"; put "| run | round | load ms | whole ms | pieces ms | against PyTorch | footprint MB |"; put "|---|---|---|---|---|---|---|"
for R in 1 2 3; do voc main "$O"; voc new "$N"; done
put ""
python3 - "$RES" <<'P' | tee -a "$OUT"
import sys, array, math, os
def load(n):
    b = open(os.path.join(sys.argv[1], n), 'rb').read()
    if n.endswith('.wav'): b = b[b.index(b'data') + 8:]
    return array.array('f', b[:len(b) // 4 * 4])
for s in ('a30-%s.wav', 'l30-%s.vae', 'a180-%s.wav', 'l180-%s.vae'):
    r = load(s % 'main'); x = load(s % 'new'); t = sum(v * v for v in r); e = sum((p - q) ** 2 for p, q in zip(x, r))
    print('- %s against main: %.1f dB%s' % (s % 'new', 10 * math.log10(t / max(e, 1e-30)), '' if len(x) == len(r) else ' (LENGTHS DIFFER)'))
P
put "done $(date -u), load $(sysctl -n vm.loadavg), results $RES"
