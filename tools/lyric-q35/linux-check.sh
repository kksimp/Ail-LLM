#!/usr/bin/env bash
# Type check only (no build) of the lyric assistant's new GPU kernels' host code on ail-linux, with the compiler that
# pin-gate-parts.sh PART=main left in $WORK/main/.ail-src. A few minutes, 4 cores. WORK=~/ail-llm-pin-e2f0 bash linux-check.sh
set -uo pipefail
NEW=5d39186b79716ee5cfeb48583783d66737e6ef08
WORK="${WORK:-$HOME/ail-llm-pin-e2f0}"; cd "$WORK" || exit 1
[ -x main/.ail-src/ail ] || { echo "run pin-gate-parts.sh PART=main first"; exit 1; }
[ -d q35/.git ] || git clone -q main q35 || exit 1
git -C q35 fetch -q https://github.com/kksimp/Ail-LLM claude/project-thread-k7hl42 && git -C q35 checkout -q --detach "$NEW" || exit 1
s=$SECONDS
(cd q35 && AIL_FIX=0 ../main/.ail-src/ail check src/main.ail) >q35-check.log 2>&1; rc=$?
grep -A6 '^error' q35-check.log | head -60
echo "q35 check $NEW: exit $rc, $((SECONDS - s)) s"
exit $rc
