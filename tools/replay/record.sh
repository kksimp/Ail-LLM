#!/usr/bin/env bash
# Records greedy runs for tools/replay/replay.py: one JSON line per prompt
# file with the prompt's ids and the ids the model chose.
#   tools/replay/record.sh MODEL_DIR OUT.jsonl [N] [PROMPT_FILE...]
# Run from the repository root after ./run.sh build. Drafting never changes
# the ids, so the runs use the default (lookup on) to be quick. A prompt
# already in OUT.jsonl is skipped. AIL_LLM_RUN names a wrapper for the model
# runs (a lock on a shared machine).
set -euo pipefail
model="${1:?MODEL_DIR}"
out="${2:?OUT.jsonl}"
n="${3:-160}"
shift 3 || shift $#
[ $# -gt 0 ] || set -- "$(dirname "$0")"/prompts/*.txt
touch "$out"
for f in "$@"; do
    name="$(basename "$f" .txt)"
    grep -q "\"name\": \"$name\"" "$out" && continue
    err="$(AIL_LLM_PROMPT_IDS=1 ${AIL_LLM_RUN:-} build/ail-llm "$model" "$(cat "$f")" -n "$n" --chat --quiet 2>&1 >/dev/null)"
    python3 - "$name" "$err" >>"$out" <<'PY'
import json, sys
name, err = sys.argv[1], sys.argv[2]
rec = {"name": name}
for line in err.splitlines():
    if line.startswith("prompt-ids "):
        rec["prompt"] = [int(x) for x in line.split()[1:]]
    elif line.startswith("ids "):
        rec["out"] = [int(x) for x in line.split()[1:]]
    elif line.startswith("drafts:"):
        rec["drafts"] = line
    elif "generated" in line:
        rec["end"] = line.rsplit("end ", 1)[-1]
print(json.dumps(rec))
PY
    echo "$name: recorded" >&2
done
