#!/usr/bin/env bash
# The lyric assistant's GPU plan on the Mac, everything one quiet booking needs (about 10 minutes after the build):
#   tools/bench/q35-mac.sh MODEL_DIR PYTHON_WITH_MLX_LM [N]
# 1. ail-llm against mlx-lm on the same prompt, twice, with the greedy tokens compared; 2. the single-precision path of
# before and longer prompt passes; 3. the products in several shapes, to pick the fastest.
set -u
cd "$(dirname "$0")/../.."
model="${1:?MODEL_DIR}"
py="${2:?PYTHON_WITH_MLX_LM}"
n="${3:-256}"
echo "== half precision (default), $(git rev-parse --short HEAD)"
for _ in 1 2; do ./run.sh q35bench "$model" "$py" -n "$n"; done
echo "== passes of 128"
AIL_LLM_Q35_PASS=128 ./run.sh q35bench "$model" "$py" -n "$n"
echo "== single precision (AIL_LLM_Q35_HALF=0, the path before)"
AIL_LLM_Q35_HALF=0 ./run.sh q35bench "$model" "$py" -n "$n"
echo "== sweep"
AIL_LLM_Q35_SWEEP=1 ./run.sh q35 "$model" x 1 2>&1 | grep -E "q35|error"
