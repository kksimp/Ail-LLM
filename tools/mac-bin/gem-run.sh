#!/usr/bin/env bash
# Gemma 4 E2B (3.1 GB), MiniCPM3 4B (2.5 GB), LFM3 1.7B (1.1 GB) and Spark-X 2.5 4B (2.6 GB) on the Mac's GPU (gem_table.py). From this folder:  ./run.sh [--remove] [--only REGEX]
# Outside the quiet booking: ./run.sh --fetch-only --only REGEX fetches the next file.
# Book: 4 cores, 3500 MB, --gpu --quiet, 60 minutes for all four files. OURS=program[,program2], LLAMA_BENCH=path.
set -euo pipefail
H="$(cd "$(dirname "$0")" && pwd)"
W="$HOME/ail-train-work/mac-gem"; mkdir -p "$W"
if [ -z "${OURS:-}" ]; then cp "$H/../mac-builds/ail-llm-fewer-jobs-macos-arm64" "$W/fewer-jobs"; chmod +x "$W/fewer-jobs"; OURS="$W/fewer-jobs"; fi
if [ -z "${LLAMA_BENCH:-}" ]; then
  for b in "$HOME"/ail-train-work/*/llama.cpp/build/bin/llama-bench "$HOME"/ail-train-work/llama.cpp/build/bin/llama-bench "$HOME"/ail-scoreboard/llama.cpp/build*/bin/llama-bench "$(command -v llama-bench || true)"; do
    [ -x "$b" ] && "$b" --list-devices 2>/dev/null | grep -qiE 'metal|mtl' && { LLAMA_BENCH="$b"; break; }
  done
fi
[ -n "${LLAMA_BENCH:-}" ] || { echo "STOP: set LLAMA_BENCH"; exit 1; }
exec python3 "$H/gem_table.py" --ours "$OURS" --llama-bench "$LLAMA_BENCH" "$@"
