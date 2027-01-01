#!/usr/bin/env bash
# The table of model families on the Mac's GPU (breadth.py). From this folder:  ./run.sh [--remove] [--only REGEX]
# Outside the quiet booking: ./run.sh --fetch-only --only REGEX fetches the next file.
# Book: 4 cores, 3500 MB, --gpu --quiet, 45 minutes for all ten files. OURS=program[,program2], LLAMA_BENCH=path.
set -euo pipefail
H="$(cd "$(dirname "$0")" && pwd)"
W="$HOME/ail-train-work/mac-breadth"; mkdir -p "$W"
if [ -z "${OURS:-}" ]; then
  # Main with PR 861 (aea1e567), it with the matrices of one input in one copy, and it on the processor.
  cp "$H/../mac-builds/ail-llm-main861-macos-arm64" "$W/main861"; chmod +x "$W/main861"
  OURS="$W/main861,$W/main861@AIL_LLM_HYB_STACK=1,$W/main861@FORM=cpu"
fi
if [ -z "${LLAMA_BENCH:-}" ]; then
  for b in "$HOME"/ail-train-work/*/llama.cpp/build/bin/llama-bench "$HOME"/ail-train-work/llama.cpp/build/bin/llama-bench "$HOME"/ail-scoreboard/llama.cpp/build*/bin/llama-bench "$(command -v llama-bench || true)"; do
    [ -x "$b" ] && "$b" --list-devices 2>/dev/null | grep -qiE 'metal|mtl' && { LLAMA_BENCH="$b"; break; }
  done
fi
[ -n "${LLAMA_BENCH:-}" ] || { echo "STOP: set LLAMA_BENCH"; exit 1; }
exec python3 "$H/breadth.py" --ours "$OURS" --llama-bench "$LLAMA_BENCH" "$@"
