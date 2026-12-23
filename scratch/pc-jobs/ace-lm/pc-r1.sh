#!/usr/bin/env bash
# Planner on the RTX 3070, round 1 (WSL2, about 15 min, GPU; the CPU is free but for two builds of about 4 min):
#  1. PR 502's planner with the pinned AIL and with a newer AIL (seed 2026.12.22a; its CUDA jobs cost less CPU, ail PR 2948): a step's time.
#  2. what one job costs with each (kbench.ail).
#  3. the planner's Q6_K products against a repacked form (nb.ail, nb.metal), synthetic weights, 1.5 GB of the card.
# Works in $WORK only: a second checkout and a results folder. Installs nothing.
set -uo pipefail
WORK="${WORK:-$HOME/ail-work/ace-lm-gpu}"
HERE="$(cd "$(dirname "$0")" && pwd)"
SHA=ca6524b61083441dca6456b5d3fc3d6309bc9a86
NEWAIL=8c04a30e881b294a6bf4b7516f6e26e1b1d2bd6c
RES="$WORK/r1-$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$RES/nb/src" "$RES/kb"
export AIL_FIX=0 AIL_GPU=cuda
OLD="$WORK/Ail-LLM-new"; NEW="$WORK/Ail-LLM-ailmain"
echo "card: $(nvidia-smi --query-gpu=name,driver_version,memory.used,utilization.gpu --format=csv,noheader 2>/dev/null || true)"
git -C "$OLD" fetch -q origin claude/project-thread-fubf24 && git -C "$OLD" checkout -q --detach "$SHA" || { echo "no $SHA"; exit 1; }
[ -d "$NEW" ] || git clone -q "$OLD" "$NEW"
git -C "$NEW" remote set-url origin "$(git -C "$OLD" remote get-url origin)"
git -C "$NEW" checkout -q -f --detach "$SHA" && echo "$NEWAIL" > "$NEW/.ail-version"
for d in "$OLD" "$NEW"; do
    (cd "$d" && ./run.sh build) >"$RES/build-$(basename "$d").log" 2>&1 || { echo "build failed: $d"; tail -5 "$RES/build-$(basename "$d").log"; }
done
REQ="$(ls -d "$WORK"/results-*/probe/request.json | tail -1)"
bench() { # name exe [env...]
    local n="$1" b="$2"; shift 2
    env "$@" AIL_LLM_ACE_BENCH=100 timeout 300 "$b" ace-lm --models "$WORK/models" --request "$REQ" --device CUDA0 </dev/null >"$RES/$n.log" 2>&1
    echo "$n: $(grep -E 'bench:|Fail|rror' "$RES/$n.log" | sed 's/.*bench: //' | tr '\n' ';')"
}
for i in 1 2; do bench "pinned-$i" "$OLD/build/ail-llm"; bench "ailmain-$i" "$NEW/build/ail-llm"; done
# launch, device and wall time of every run of a step (no graphs)
env AIL_GPU_CU_TIMING=1 AIL_LLM_ACE_BENCH=20 timeout 300 "$NEW/build/ail-llm" ace-lm --models "$WORK/models" --request "$REQ" --device CUDA0 </dev/null >"$RES/timing.log" 2>&1
echo "timing (no graphs), last steps:"; grep "cuda run" "$RES/timing.log" | tail -3
A="$NEW/.ail-src/ail"
cp "$HERE/kbench.ail" "$RES/kb/"
for d in "$OLD" "$NEW"; do
    n="kb-$(basename "$d")"
    (cd "$RES/kb" && "$d/.ail-src/ail" build kbench.ail -o "$n") >"$RES/$n.build.log" 2>&1 || tail -5 "$RES/$n.build.log"
    echo "## $n"; timeout 200 "$RES/kb/$n" 2>&1 | grep -E "jobs (100|300) grid 256"
    echo "## $n, no graphs"; AIL_CUDA_GRAPH=0 timeout 200 "$RES/kb/$n" 2>&1 | grep -E "jobs (100|300) grid 256"
done
cp "$HERE/nb.ail" "$RES/nb/src/main.ail"; cp "$HERE/nb.metal" "$RES/nb/"; printf 'package nb unsafe allow\n' > "$RES/nb/src/ail.pkg"
(cd "$RES/nb" && "$A" build src/main.ail -o nb) >"$RES/nb.build.log" 2>&1 || tail -5 "$RES/nb.build.log"
for i in 1 2; do echo "## products, round $i"; timeout 300 "$RES/nb/nb" "$RES/nb/nb.metal" 36 20 2>&1; done
echo "logs: $RES"
