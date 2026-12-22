#!/usr/bin/env bash
# Lane rec-cpu, PC job (WSL2): the check for the Ail-LLM PR of claude/rec-cpu-vocmm (Seed-VC vocoder on mm32_panels_at).
# A = main just before PR 546, B = main with it (same AIL pin). Builds both, runs B's tests and
# parcheck, then checks the vocoder's output (SNR against the torch dump, at least 90 dB) and times A and B
# interleaved at 12 and 24 threads, heap automatic (the default) and SV_GC_MB=2048 (12 threads), PyTorch re-timed.
# Needs what pc-vocmm.sh needed; downloads no weights. Report: $RES/summary.txt, last line PASS or FAIL. ~25 min.
set -euo pipefail
A_SHA=a922a924171da1d0a2b422e26ce2c4afc3549281
B_SHA=de0da6f9102d6f32bf44d5216223561a383be1d2
SV="${SV:-$HOME/ail-work/seedvc}"
VW="${VW:-$HOME/ail-work/seedvc-voc}"
WORK="${WORK:-$HOME/ail-work/rec-cpu-voc}"
RES="$WORK/results-pr-$(date -u +%Y%m%dT%H%MZ)"
mkdir -p "$RES"
bad=0
log() { echo "[$(date +%T)] $*" | tee -a "$RES/summary.txt"; }
die() { log "$*"; log "FAIL"; exit 1; }
log "host $(hostname), $(nproc) cpus, $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
PY="$SV/venv/bin/python"; CK="$SV/ckpt/bigvgan"; W="$SV/seedvc.safetensors"
DUMP="$(ls -d "$VW"/results-*/dump 2>/dev/null | tail -1 || true)"
[ -n "$DUMP" ] && [ -e "$DUMP/wav_pieces.f32" ] || die "no torch dump: run music-parity/seedvc-voc/pc-voc.sh first"
for f in "$PY" "$CK/bigvgan_generator.pt" "$W" "$VW/ref.py"; do [ -e "$f" ] || die "missing $f"; done
log "torch dump $DUMP"
build() { # dir sha
    [ -d "$1/.git" ] || git clone -q https://github.com/kksimp/Ail-LLM "$1" || die "clone failed"
    { git -C "$1" fetch -q origin && git -C "$1" checkout -q -f --detach "$2"; } || die "checkout $2 failed"
    rm -f "$1/build/ail-llm"
    (cd "$1" && env -u AIL ./run.sh build) >"$RES/build-$(basename "$1").log" 2>&1 || { tail -20 "$RES/build-$(basename "$1").log"; die "build $2 failed"; }
    log "built $(basename "$1") at $(git -C "$1" rev-parse --short HEAD), AIL $(cut -c1-8 "$1/.ail-version")"
}
build "$WORK/llm-a" "$A_SHA"
build "$WORK/llm-b" "$B_SHA"
if (cd "$WORK/llm-b" && .ail-src/ail test src/main.ail) >"$RES/test.log" 2>&1; then log "tests ok: $(tail -1 "$RES/test.log")"; else bad=1; log "tests FAILED: $(tail -3 "$RES/test.log" | tr '\n' ' ')"; fi
if (cd "$WORK/llm-b" && env -u AIL ./run.sh parcheck) >"$RES/parcheck.log" 2>&1; then log "parcheck clean"; else bad=1; log "parcheck FAILED: $(tail -3 "$RES/parcheck.log" | tr '\n' ' ')"; fi
one() { # a|b threads run gc-mb
    local o="$RES/$1-t$2-gc$4-$3" s
    AIL_THREADS=$2 SV_GC_MB=$4 SV_PROF=1 "$WORK/llm-$1/build/ail-llm" seedvc voc "$W" "$DUMP" >"$o.out" 2>"$o.err" || { tail -5 "$o.err" | tee -a "$RES/summary.txt"; die "$1 t$2 gc $4 failed"; }
    s="$(cat "$o.out" "$o.err" | grep -E '^vocoder|SNR' | tr '\n' ';')"
    log "$1 t$2 gc $4 run $3: $s"
    # Both waveforms (whole and pieces) must print an SNR of at least 90 dB.
    cat "$o.out" "$o.err" | grep -oE 'SNR [0-9.]+' | awk '$2 >= 90 { n++ } END { exit n == 2 ? 0 : 1 }' || { bad=1; log "$1 t$2 gc $4: SNR under 90 dB or missing"; }
}
for th in 12 24; do
    log "torch f32 t$th: $(ATEN_CPU_CAPABILITY=avx2 "$PY" "$VW/ref.py" "$CK" "$RES/tdump" "$th" 3 2>"$RES/torch$th.log" | tail -1)"
    for run in 1 2 3; do for v in a b; do one $v $th $run 0; done; done
done
for run in 1 2; do for v in a b; do one $v 12 $run 2048; done; done
# The profile that trapped before the branch's guard must run.
SV_PROF=2 AIL_THREADS=12 "$WORK/llm-b/build/ail-llm" seedvc voc "$W" "$DUMP" >"$RES/prof2.out" 2>&1 && log "SV_PROF=2 runs" || { bad=1; log "SV_PROF=2 FAILED: $(tail -2 "$RES/prof2.out" | tr '\n' ' ')"; }
if [ "$bad" = 0 ]; then log "PASS"; else log "FAIL"; fi
echo "results: $RES"
exit "$bad"
