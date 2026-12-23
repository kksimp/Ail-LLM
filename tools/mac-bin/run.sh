#!/usr/bin/env bash
# Mac job (M2, Metal): the models PR 618 brings to the GPU, ail-llm against llama.cpp's Metal build.
#   bash run.sh fetch    once, not a timing: 3.0 GB into $WORK/models   (book: 1 core, 300 MB, 20 minutes)
#   bash run.sh          tokens against the CPU, then 5 rounds in turn  (book: 4 cores, 4000 MB, 30 minutes, --gpu --quiet)
# Needs beside it: gpurace.py, prompt.txt, ail-llm-mac, SHA256SUMS. LLAMA_BENCH=path picks llama.cpp's Metal llama-bench;
# without it the script looks in the usual places. Extra arguments go to gpurace.py (--reps 3, --only granite).
# Works in $WORK (default ~/ail-train-work/gpu-breadth). Installs nothing, deletes nothing. When the results are in,
# $WORK can go with ~/mac-share/clean. Stops under 10 GB of free disk; waits while Discord is open or the load is 3 or more.
set -uo pipefail
H="$(cd "$(dirname "$0")" && pwd)"
WORK="${WORK:-$HOME/ail-train-work/gpu-breadth}"; mkdir -p "$WORK/models"
for f in gpurace.py prompt.txt ail-llm-mac; do
    [ "$(shasum -a 256 "$H/$f" | cut -d' ' -f1)" = "$(awk -v f="$f" '$2==f{print $1}' "$H/SHA256SUMS")" ] || { echo "STOP: $f is missing or changed"; exit 1; }
done
if [ "${1:-}" = fetch ]; then exec python3 "$H/gpurace.py" fetch --models "$WORK/models"; fi
cp "$H/ail-llm-mac" "$WORK/ail-llm" && chmod +x "$WORK/ail-llm"
if [ -z "${LLAMA_BENCH:-}" ]; then
    for b in "$HOME"/ail-train-work/*/llama.cpp/build/bin/llama-bench "$HOME"/ail-train-work/llama.cpp/build/bin/llama-bench \
             "$HOME"/ail-scoreboard/llama.cpp/build*/bin/llama-bench "$(command -v llama-bench || true)"; do
        case "$b" in *cpu*) continue;; esac
        [ -n "$b" ] && [ -x "$b" ] && "$b" --list-devices 2>/dev/null | grep -qiE 'metal|mtl' && { LLAMA_BENCH="$b"; break; }
    done
fi
[ -n "${LLAMA_BENCH:-}" ] || { echo "STOP: no Metal llama-bench found; set LLAMA_BENCH=path"; exit 1; }
echo "llama-bench: $LLAMA_BENCH"
exec python3 "$H/gpurace.py" race --models "$WORK/models" --work "$WORK" --ours "$WORK/ail-llm" --llama-bench "$LLAMA_BENCH" "$@"
