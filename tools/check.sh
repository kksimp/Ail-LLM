#!/usr/bin/env bash
# Checks ail-llm against the NumPy reference (tools/ref/ref.py) on a few
# prompts: the tokenizer's ids and the greedy tokens must be identical.
# Needs python3 with numpy and tokenizers (installed into .venv-ref if missing).
set -euo pipefail
cd "$(dirname "$0")/.."
model="${1:?usage: tools/check.sh MODEL_DIR}"
py=python3
if ! $py -c 'import numpy, tokenizers' 2>/dev/null; then
    [ -d .venv-ref ] || python3 -m venv .venv-ref
    .venv-ref/bin/pip -q install numpy tokenizers
    py=.venv-ref/bin/python
fi
n=8
fails=0
while IFS= read -r prompt; do
    [ -z "$prompt" ] && continue
    printf '%s' "$prompt" > build/check-prompt.txt
    want_ids="$($py -c 'import sys; from tokenizers import Tokenizer; t = Tokenizer.from_file(sys.argv[1] + "/tokenizer.json"); print(" ".join(map(str, t.encode(open(sys.argv[2]).read()).ids)))' "$model" build/check-prompt.txt)"
    got_ids="$(build/ail-llm tokenize "$model" build/check-prompt.txt)"
    if [ "$want_ids" != "$got_ids" ]; then
        echo "FAIL tokenize: $prompt"; fails=$((fails + 1)); continue
    fi
    want="$($py tools/ref/ref.py "$model" "$prompt" "$n" | sed -n 's/^gen_ids //p')"
    got="$(build/ail-llm "$model" --ids "$got_ids" -n "$n" --quiet 2>&1 | sed -n 's/^ids //p')"
    if [ "$want" == "$got" ]; then
        echo "ok   $prompt"
    else
        echo "FAIL $prompt"; echo "  want $want"; echo "  got  $got"; fails=$((fails + 1))
    fi
done < tools/check-prompts.txt
[ "$fails" -eq 0 ] && echo "all match" || { echo "$fails failed"; exit 1; }
