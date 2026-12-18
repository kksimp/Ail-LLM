#!/usr/bin/env bash
# moe-cpu: the MoE and hybrid scoreboard rows on the Mac with the singles fold (Ail-LLM draft PR 411 built
# with AIL draft PR 2746), against main with its pinned AIL. Reuses the parity scoreboard job (same
# settings, quiet-machine wait, internal-disk rule); copy the scoreboard folder next to this one or set SB.
#
#   bash run.sh            (from this folder; nothing to set)
#
# Knobs: SB=PATH (scoreboard folder, default ../../parity-2026-12-18/scoreboard as copied, else the
# project-files path), ONLY (default olmoe-1b-7b,granite-h-350m), AIL_REF (default the 2746 branch).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
SB="${SB:-}"
for c in "$HERE/../scoreboard" "$HERE/../parity-2026-12-18/scoreboard" "$HERE/../../parity-2026-12-18/scoreboard"; do
  [ -z "$SB" ] && [ -f "$c/run.sh" ] && SB="$c"
done
[ -n "$SB" ] && [ -f "$SB/run.sh" ] || { echo "set SB= to the scoreboard folder"; exit 1; }
ONLY="${ONLY:-olmoe-1b-7b,granite-h-350m}"
AIL_REF="${AIL_REF:-claude/project-thread-okipzn-kqs}"
PR_REF="${PR_REF:-claude/q8f-1797624407}"
WORK="${WORK:-$HOME/ail-scoreboard}"
mkdir -p "$WORK/logs"
a="$WORK/ail-singles"
[ -d "$a/.git" ] || git clone -q https://github.com/kksimp/ail.git "$a" || { echo "ail clone failed"; exit 1; }
( cd "$a" && git fetch -q origin "$AIL_REF" && git checkout -q --detach FETCH_HEAD ) || { echo "no $AIL_REF"; exit 1; }
echo "[mac-singles] AIL $(cd "$a" && git rev-parse --short HEAD) for $PR_REF"
# Ail-LLM's clone in the scoreboard work dir must know the PR branch.
d="$WORK/Ail-LLM"
[ -d "$d/.git" ] && ( cd "$d" && git fetch -q origin "$PR_REF:refs/remotes/origin/$PR_REF" )
echo "[mac-singles] main with its pinned AIL"
ONLY="$ONLY" bash "$SB/run.sh" origin/main
echo "[mac-singles] PR 411 with AIL 2746"
( cd "$d" 2>/dev/null && git fetch -q origin "$PR_REF:refs/remotes/origin/$PR_REF" )
AIL="$a/ail" ONLY="$ONLY" bash "$SB/run.sh" "origin/$PR_REF"
echo "[mac-singles] done: the two newest scoreboard-*.md in $WORK/results"
