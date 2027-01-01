#!/usr/bin/env bash
# Checks ail-llm against the NumPy reference (tools/ref/ref.py) on a few
# prompts: the tokenizer's ids and the greedy tokens must be identical.
# Needs python3 with numpy, tokenizers and gguf (gguf-py, for the I-quant formats) (installed into .venv-ref if missing).
#
#   tools/check.sh FILE.gguf            the same for a GGUF file: the tokens, and the ids against llama.cpp's
#       when LLAMA_TOKENIZE names its llama-tokenize (else the ids are ail-llm's)
#   tools/check.sh MODEL_DIR            the CPU build: every token identical ("all match"),
#       with the exact cache (--kv f64) and with the default half-precision cache. With the
#       default cache a generation may leave the reference only at a token where the
#       reference's top two logits are closer than F16_MARGIN (default 0.05) or than
#       F16_REL (default 0.01) times the top logit, reported as "near"; the logits move by
#       about 0.03 at most on models whose logits are near 10, more where they are larger
#       (Pythia's top logits are about 16, and llama.cpp's f32 run picks otherwise there too).
#   CHECK_EXTRA="--gpu-layers exact" tools/check.sh FILE.gguf   the same with flags added to every generation
#   tools/check.sh MODEL_DIR --accel    the GPU build (build/ail-llm-accel, f32 on the GPU):
#       the ids must still be identical, and the greedy tokens identical up to the first
#       token where the reference's top two logits are closer than ACCEL_MARGIN (default
#       0.25); the GPU's f32 rounding may pick the other one there, and the rest of that
#       generation is not compared. Prints "all within margin".
set -euo pipefail
# The exact mode where a run names none (src/llm/auto.ail).
export AIL_LLM_AUTO="${AIL_LLM_AUTO:-0}"
cd "$(dirname "$0")/.."
model="${1:?usage: tools/check.sh MODEL_DIR [--accel]}"
bin=build/ail-llm
accel=
if [ "${2:-}" = --accel ]; then
    accel=1
    bin=build/ail-llm-accel
    export AIL_LLM_ACCEL=1
fi
# A GGUF file has no tokenizer.json to check the ids against: the reference
# (tools/ref/gguf_ref.py) is given ail-llm's ids, and only the tokens are compared.
gguf=
case "$model" in *.gguf) gguf=1 ;; esac
margin="${ACCEL_MARGIN:-0.25}"
margin16="${F16_MARGIN:-0.05}"
py=python3
if ! $py -c 'import numpy, tokenizers, gguf' 2>/dev/null; then
    [ -d .venv-ref ] || python3 -m venv .venv-ref
    .venv-ref/bin/pip -q install numpy "tokenizers<1" gguf
    py=.venv-ref/bin/python
fi
# Whether the first differing token is one where the reference's top two logits are closer
# than the margin (reads ref.py's "tok ID logit L margin M" lines on stdin).
near_prog='
import sys
want, got, margin = sys.argv[1].split(), sys.argv[2].split(), float(sys.argv[3])
rel = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
toks = [l.split() for l in sys.stdin if l.startswith("tok ")]
margins = [float(t[-1]) for t in toks]
logits = [abs(float(t[3])) for t in toks]
for j, (w, g) in enumerate(zip(want, got)):
    if w != g:
        if margins[j] < max(margin, rel * logits[j]):
            print(f"diverges at token {j}, reference margin {margins[j]}")
            sys.exit(0)
        sys.exit(1)
sys.exit(1)
'
n=8
fails=0
near=0
while IFS= read -r prompt; do
    [ -z "$prompt" ] && continue
    printf '%s' "$prompt" > build/check-prompt.txt
    got_ids="$($bin tokenize "$model" build/check-prompt.txt)"
    if [ -n "$gguf" ] && [ -n "${LLAMA_TOKENIZE:-}" ]; then
        # llama.cpp's own ids for the prompt (BOS included as it adds it).
        want_ids="$("$LLAMA_TOKENIZE" -m "$model" -f build/check-prompt.txt --ids --no-escape --log-disable 2>/dev/null | tr -d '[],\r' | xargs)"
        # llama-tokenize adds the special tokens only when the file adds BOS;
        # a file that adds EOS alone (T5) gets it from llama-simple and from us.
        want_ids="$want_ids$($py -c 'import sys; sys.path.insert(0, "tools/ref"); from gguf_ref import read_gguf
m = read_gguf(sys.argv[1])[1]
if m.get("tokenizer.ggml.add_eos_token") and not m.get("tokenizer.ggml.add_bos_token", True): print(" %d" % m["tokenizer.ggml.eos_token_id"], end="")' "$model")"
        if [ "$want_ids" != "$got_ids" ]; then
            echo "FAIL tokenize: $prompt"; echo "  want $want_ids"; echo "  got  $got_ids"; fails=$((fails + 1)); continue
        fi
    fi
    if [ -n "$gguf" ]; then
        ref="$($py tools/ref/gguf_ref.py "$model" "$got_ids" "$n")"
    else
        want_ids="$($py -c 'import sys; from tokenizers import Tokenizer; t = Tokenizer.from_file(sys.argv[1] + "/tokenizer.json"); print(" ".join(map(str, t.encode(open(sys.argv[2]).read()).ids)))' "$model" build/check-prompt.txt)"
        if [ "$want_ids" != "$got_ids" ]; then
            echo "FAIL tokenize: $prompt"; fails=$((fails + 1)); continue
        fi
        ref="$($py tools/ref/ref.py "$model" "$prompt" "$n")"
    fi
    want="$(sed -n 's/^gen_ids //p' <<< "$ref")"
    got="$($bin "$model" --ids "$got_ids" -n "$n" --quiet --kv f64 ${CHECK_EXTRA:-} 2>&1 | sed -n 's/^ids //p')"
    got16="$($bin "$model" --ids "$got_ids" -n "$n" --quiet ${CHECK_EXTRA:-} 2>&1 | sed -n 's/^ids //p')"
    if [ "$want" == "$got" ] && [ -z "$accel" ] && [ "$want" != "$got16" ]; then
        if verdict="$(python3 -c "$near_prog" "$want" "$got16" "$margin16" "${F16_REL:-0.01}" <<< "$ref")"; then
            echo "near $prompt (default cache: $verdict)"; near=$((near + 1))
        else
            echo "FAIL $prompt (default cache)"; echo "  want $want"; echo "  got  $got16"; fails=$((fails + 1))
        fi
    elif [ "$want" == "$got" ]; then
        echo "ok   $prompt"
    elif [ -n "$accel" ] && verdict="$(python3 -c "$near_prog" "$want" "$got" "$margin" <<< "$ref")"; then
        echo "near $prompt ($verdict)"; near=$((near + 1))
    else
        echo "FAIL $prompt"; echo "  want $want"; echo "  got  $got"; fails=$((fails + 1))
    fi
done < tools/check-prompts.txt
if [ "$fails" -ne 0 ]; then
    echo "$fails failed"; exit 1
fi
if [ -n "$accel" ]; then
    echo "all within margin ($near near)"
elif [ "$near" -ne 0 ]; then
    echo "all match ($near near with the default cache)"
else
    echo "all match"
fi
