#!/usr/bin/env bash
# The checker gate against a re-prompt (docs/GATE.md): each task of tools/gate/tasks is
# completed twice, one after the other: with the gate, and plainly with the diagnostics
# sent back as a new chat turn (up to 2 turns). Prints the table of summary.py.
#   tools/gate/run.sh MODEL_DIR [OUT_DIR] [N]
# Builds build/ail-llm through ./run.sh (which clones the pinned AIL into .ail-src) and checks
# with that AIL; AIL_LLM_AIL=/path/to/ail (or AIL, as for ./run.sh) picks another.
set -euo pipefail
cd "$(dirname "$0")/../.."
model="${1:?usage: tools/gate/run.sh MODEL_DIR [OUT_DIR] [N]}"
out="${2:-build/gate-runs}"
n="${3:-120}"
./run.sh build
ail="${AIL_LLM_AIL:-${AIL:-$PWD/.ail-src/ail}}"
mkdir -p "$out"
for f in tools/gate/tasks/*.ail; do
    name="$(basename "$f" .ail)"
    # `verify` is `gate` and, after it, the cache compared with a fresh run's.
    ./build/ail-llm gate "$model" "$f" verify "$n" "$ail" > "$out/$name.gate.txt"
    ./build/ail-llm gate "$model" "$f" reprompt "$n" "$ail" > "$out/$name.reprompt.txt"
    echo "$name done" >&2
done
python3 tools/gate/summary.py "$out"
