#!/usr/bin/env bash
# Checker-guided decoding (--check-guided, docs/USAGE.md) against plain greedy decoding on
# the AIL-writing prompts of tools/guide/prompts.txt (one chat turn each, the system prompt of
# system.txt): `ail check` on each answer's first code block, tok/s, and the guide's cost.
#   tools/guide/run.sh MODEL_DIR [N] [OUT_DIR]
# Arms: plain (default drafts), plain --no-lookup, guided, guided without forced runs,
# guided without head rows. Builds through ./run.sh; checks with the pinned AIL (.ail-src/ail),
# or AIL_LLM_AIL / AIL.
set -euo pipefail
cd "$(dirname "$0")/../.."
model="${1:?usage: tools/guide/run.sh MODEL_DIR [N] [OUT_DIR]}"
n="${2:-300}"
out="${3:-build/guide-runs}"
./run.sh build
ail="${AIL_LLM_AIL:-${AIL:-$PWD/.ail-src/ail}}"
exec python3 tools/guide/measure.py build/ail-llm "$model" "$n" "$out" "$ail"
