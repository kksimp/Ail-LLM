#!/usr/bin/env bash
# Lane seedvc-cfm, Mac job 2: (1) candidate product kernels for the diffusion, a pass timed job by job;
# (2) the weights read from the file by four tasks (SV_READ unset) against through the mapping (SV_READ=0), whole conversions.
#   BIN=/path/to/ail-llm bash mac-sweep.sh       sweep.h and variants.txt lie beside this script.
# Needs mac-vc.sh prep's files in ~/ail-train-work/seedvc-mac. One process at a time, under 2 GB. Downloads and deletes nothing;
# stops under 10 GB free disk or with Discord open.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; W="$HOME/ail-train-work/seedvc-mac"
B="${BIN:?set BIN}"; WT="$W/seedvc.safetensors"
RES="$W/results-sweep-$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$RES" && cp "$HERE/sweep.h" "$HERE/variants.txt" "$RES/" && cd "$W" || exit 1
OUT="$RES/result.md"
put() { echo "$*" | tee -a "$OUT"; }
die() { put "STOP: $*"; exit 1; }
free_gb() { df -g "$HOME" | awk 'NR==2{print $4}'; }
ok() { [ "$(free_gb)" -ge 10 ] || die "under 10 GB free disk"; if pgrep -x Discord >/dev/null; then die "Discord is open"; fi; }
for f in "$B" "$WT" src10.wav ref10.wav; do [ -s "$f" ] || die "missing $f"; done
ok; put "# seedvc-cfm sweep, $(sysctl -n machdep.cpu.brand_string), GPU cores $(ioreg -rc AGXAccelerator 2>/dev/null | awk -F'= ' '/"gpu-core-count"/{print $2; exit}'), $(date -u), load $(sysctl -n vm.loadavg), binary $(shasum -a 256 "$B" | cut -c1-12)"
go() { # name steps
    ok; /usr/bin/time -l "$B" seedvc convert "$WT" src10.wav ref10.wav "$RES/$1.wav" --steps "$2" --gpu >"$RES/$1.log" 2>&1
    local rc=$?; [ $rc = 0 ] || put "- $1: exit $rc: $(tail -3 "$RES/$1.log")"
}
one() { # name: a line of the pass and of each kind of product, in ms
    local same="-"; [ -s "$RES/base.wav" ] && { cmp -s "$RES/base.wav" "$RES/$1.wav" && same="same bytes" || same="DIFFERS"; }
    put "| $1 | $(awk '/a pass of/{for(i=1;i<=NF;i++) if($i=="us"){print int($(i-1)/1000+.5); exit}}' "$RES/$1.log") | $(for k in 'w1 w3' qkv w2 wo skip merge attention; do awk -v k="  $k:" 'index($0,k)==1{for(i=1;i<=NF;i++) if($i=="us,"){printf "%.1f | ", $(i-1)/1000}}' "$RES/$1.log"; done)$same |"
    grep -iE 'CPU does|runs on the CPU|error' "$RES/$1.log" | head -4 | tee -a "$OUT"
}
put ""; put "## One pass (2 x 1,722 frames), ms: the whole, then each kind of job alone"
put "| kernel | pass | w1 w3 | qkv | w2 | wo | skip | merge | attention | WAV against base (2 steps) |"; put "|---|---|---|---|---|---|---|---|---|---|"
export SV_PROF=gpu
go base 2; one base
while read -r n v; do
    [ -n "$n" ] || continue
    export SV_DIT_MSL="$RES/sweep.h" SV_DIT_SWEEP="$v"; go "$n" 2; unset SV_DIT_SWEEP SV_DIT_MSL; one "$n"
done < "$RES/variants.txt"
go base2 2; one base2
unset SV_PROF
put ""; put "## Whole conversions, 30 steps: the weights through the mapping (old) and read by four tasks (new)"
for r in 1 2 3; do for k in old new; do
    n="$k$r"; if [ $k = old ]; then export SV_READ=0; else unset SV_READ; fi
    SV_PROF=1 go "$n" 30
    put "- $n: $(awk '/ real /{print $1}' "$RES/$n.log" | tail -1) s wall, footprint $(awk '/peak memory footprint/{print int($1/1048576)}' "$RES/$n.log") MB; $(grep -E '^(load|content|pitch|diffusion|vocoder|total)|layers up' "$RES/$n.log" | tr '\n' ';')"
    cmp -s "$RES/old1.wav" "$RES/$n.wav" || put "  its WAV DIFFERS from old1's"
done; done
put "done $(date -u), load $(sysctl -n vm.loadavg), free disk $(free_gb) GB, results $RES"
