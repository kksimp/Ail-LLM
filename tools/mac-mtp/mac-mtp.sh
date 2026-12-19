#!/usr/bin/env bash
# Lane mtp, Mac run: Qwen 3.5 4B Q4_K_M with ggml-org's MTP sidecar, ail-llm plain vs
# `--helper mtp-...gguf` (with the self-check, and held on) vs llama.cpp plain vs draft-mtp,
# CPU, then ail-llm --gpu-token stdh plain for reference. Quiet-Mac rule: run only with no
# mac-gate and load under 3. Needs ~4 GB on internal disk; deletes the models at the end.
set -euo pipefail
W=~/ail-train-work/mtp-lane; mkdir -p "$W"; cd "$W"
free_gb=$(df -g ~ | awk 'NR==2{print $4}'); [ "$free_gb" -ge 14 ] || { echo "only ${free_gb} GB free, need 14"; exit 1; }
[ -d Ail-LLM ] || git clone -q https://github.com/kksimp/Ail-LLM
git -C Ail-LLM fetch -q origin main && git -C Ail-LLM checkout -q origin/main
(cd Ail-LLM && ./run.sh build)
if [ ! -x llama.cpp/build/bin/llama-speculative-simple ]; then
  [ -d llama.cpp ] || git clone -q --depth 1 https://github.com/ggml-org/llama.cpp
  cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF >/dev/null
  cmake --build llama.cpp/build -j8 --target llama-completion llama-speculative-simple >/dev/null
fi
mkdir -p models
for f in Qwen3.5-4B-Q4_K_M.gguf mtp-Qwen3.5-4B-Q4_0.gguf; do
  [ -f models/$f ] || curl -sL -o models/$f https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF/resolve/main/$f
done
M=$PWD/models/Qwen3.5-4B-Q4_K_M.gguf; S=$PWD/models/mtp-Qwen3.5-4B-Q4_0.gguf
out=$W/result-$(hostname -s)-$(date -u +%Y%m%dT%H%MZ).md
{
  echo "# MTP lane Mac run $(date -u) uptime: $(uptime)"
  echo; echo "## CPU, --act 8 (llama.cpp CPU: -ngl 0 via LLAMA_ARG_N_GPU_LAYERS=0)"
  (cd Ail-LLM && LLAMA_ARG_N_GPU_LAYERS=0 python3 tools/draftbench/mtp/mtpbench.py "$M" -n 96 --reps 2 --mtp-file "$S" \
     --llama "$W/llama.cpp/build/bin" --variants "plain;mtp;mtp!" -- --act 8)
  echo; echo "## CPU exact mode (no --act 8), ail only"
  (cd Ail-LLM && python3 tools/draftbench/mtp/mtpbench.py "$M" -n 96 --reps 2 --mtp-file "$S" --variants "plain;mtp!")
} 2>&1 | tee "$out"
rm -f models/*.gguf
echo "wrote $out"
