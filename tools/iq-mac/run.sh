#!/usr/bin/env bash
# iquants Mac job (2026-12-18): Qwen2.5 1.5B I-quants on the CPU, ail-llm with and without the ARM64 run kernels
# (AIL PR 2744) against llama.cpp CPU. Prompt 396 tokens and decode 64 tokens, 1 and 4 threads.
#
#   bash run.sh          (macOS on Apple Silicon; sets itself up in $WORK, default ~/iq-mac)
#
# Builds:
#   without = Ail-LLM claude/iq-mac-1797629743 (draft 379 + 359: the I-quant and IQ4_XS hookups) on AIL 5126700d5
#             (main + 2721/2726/2730, 2729 + 2735, 2717: x86-64 run kernels only)
#   with    = the same Ail-LLM on AIL 2e1ef2a04 (5126700d5 + the ARM64 run kernels of PR 2744)
#   llama   = llama.cpp 6790357, CPU only (Metal off), or $LLAMA_BENCH
# Models: made here from bartowski's Qwen2.5-1.5B-Instruct f16 and its imatrix (public, downloaded once) with
#   llama-quantize --pure (every tensor the format, as the cloud tables): IQ1_S IQ1_M IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S
#   IQ4_XS. About 9 GB in $WORK/models; KEEP=0 deletes the f16 at the end. Needs 22 GB free on the internal disk.
# Timing waits for a quiet Mac (load under 3, no mac-gate). 2 rounds interleaved, best taken.
# Also checks the two builds give the same logits on each model (they differ only if a kernel is wrong).
# Output: $WORK/result.md, printed at the end. Knobs: FMTS="IQ2_XXS IQ4_XS", ROUNDS=2, WORK=dir.
set -u
WORK="${WORK:-$HOME/iq-mac}"; mkdir -p "$WORK/models"; cd "$WORK"
LOG="$WORK/log.txt"; OUT="$WORK/result.md"; : > "$LOG"
say() { echo "[iq-mac] $*" | tee -a "$LOG" >&2; }
FMTS="${FMTS:-IQ1_S IQ1_M IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_XS}"
ROUNDS="${ROUNDS:-2}"
LLM_REF=claude/iq-mac-1797629743
AIL_WITHOUT=5126700d5
AIL_WITH=2e1ef2a04
HERE="$(cd "$(dirname "$0")" && pwd)"
PROMPT="$HERE/p396.txt"; [ -f "$PROMPT" ] || PROMPT="$HERE/../p396.txt"
[ -f "$PROMPT" ] || { say "missing p396.txt next to run.sh"; exit 1; }
cp "$PROMPT" "$WORK/p396.txt"; PROMPT="$WORK/p396.txt"

free_gb() { df -g "$WORK" 2>/dev/null | awk 'NR==2{print $4}'; }
getrepo() { # dir url ref
  [ -d "$1/.git" ] || git clone -q "$2" "$1" || { say "clone $2 failed"; exit 1; }
  ( cd "$1" && git fetch -q origin 2>/dev/null; git fetch -q origin "$3" 2>/dev/null
    git checkout -q --detach "origin/$3" 2>/dev/null || git checkout -q --detach "$3" 2>/dev/null || git checkout -q --detach FETCH_HEAD ) \
    || { say "no $3 in $2"; exit 1; }
}

# 1. Builds.
getrepo llm https://github.com/kksimp/Ail-LLM.git "$LLM_REF"
getrepo ail-without https://github.com/kksimp/ail.git "$AIL_WITHOUT"
getrepo ail-with https://github.com/kksimp/ail.git "$AIL_WITH"
for b in without with; do
  if [ ! -x "$WORK/ail-llm-$b" ]; then
    say "building ail-llm $b (the AIL compiler builds first: takes a while)"
    ( cd llm && rm -f build/ail-llm && AIL="$WORK/ail-$b/ail" ./run.sh build ) >>"$LOG" 2>&1
    cp llm/build/ail-llm "$WORK/ail-llm-$b" 2>/dev/null || { say "build $b failed, see $LOG"; exit 1; }
  fi
done
LB="${LLAMA_BENCH:-}"
[ -z "$LB" ] && LB=$(ls -d "$HOME"/ail-scoreboard/llama.cpp/build-cpu*/bin/llama-bench 2>/dev/null | head -1)
if [ -z "$LB" ]; then
  getrepo llama.cpp https://github.com/ggml-org/llama.cpp.git 6790357
  say "building llama.cpp (CPU only)"
  ( cmake -S llama.cpp -B llama.cpp/build-cpu -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF -DGGML_BLAS=OFF \
      -DLLAMA_CURL=OFF && cmake --build llama.cpp/build-cpu --target llama-bench llama-quantize -j ) >>"$LOG" 2>&1
  LB="$WORK/llama.cpp/build-cpu/bin/llama-bench"
fi
[ -x "$LB" ] || { say "no llama-bench, see $LOG"; exit 1; }
LQ="$(dirname "$LB")/llama-quantize"
if [ ! -x "$LQ" ]; then
  getrepo llama.cpp https://github.com/ggml-org/llama.cpp.git 6790357
  ( cmake -S llama.cpp -B llama.cpp/build-cpu -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF -DGGML_BLAS=OFF \
      -DLLAMA_CURL=OFF && cmake --build llama.cpp/build-cpu --target llama-quantize -j ) >>"$LOG" 2>&1
  LQ="$WORK/llama.cpp/build-cpu/bin/llama-quantize"
fi

# 2. Models.
HF=https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF/resolve/main
F16="$WORK/models/qwen15-f16.gguf"; IM="$WORK/models/qwen15.imatrix"
need=0; for f in $FMTS; do [ -f "$WORK/models/q-$f.gguf" ] || need=1; done
if [ $need = 1 ]; then
  [ -f "$F16" ] && [ -f "$IM" ] || { g=$(free_gb); [ "${g:-0}" -ge 22 ] || { say "only ${g} GB free, need 22"; exit 1; }; }
  [ -f "$IM" ] || curl -fsSL -o "$IM" "$HF/Qwen2.5-1.5B-Instruct.imatrix" || { say "imatrix download failed"; exit 1; }
  [ -f "$F16" ] || { say "downloading the f16 (3.1 GB)"; curl -fsSL -o "$F16.part" "$HF/Qwen2.5-1.5B-Instruct-f16.gguf" && mv "$F16.part" "$F16"; } || { say "f16 download failed"; exit 1; }
  for f in $FMTS; do
    [ -f "$WORK/models/q-$f.gguf" ] && continue
    say "quantizing $f"
    "$LQ" --imatrix "$IM" --pure "$F16" "$WORK/models/q-$f.gguf" "$f" 8 >>"$LOG" 2>&1 || { say "quantize $f failed"; rm -f "$WORK/models/q-$f.gguf"; }
  done
  [ "${KEEP:-1}" = 0 ] && rm -f "$F16"
fi

# 3. Timing.
quiet() {
  local w=0
  while :; do
    l=$(sysctl -n vm.loadavg | awk '{print int($2)}')
    if [ "$l" -lt 3 ] && ! pgrep -f mac-gate >/dev/null; then return; fi
    [ $w = 0 ] && say "waiting for a quiet Mac (load $l)"
    w=1; sleep 30
  done
}
pp() { AIL_THREADS=$2 "$WORK/ail-llm-$1" "$3" x --prompt-file "$PROMPT" -n 1 --act 8 --no-lookup 2>&1 | grep -o "prompt [0-9]* tok in [0-9]* ms ([0-9.]*" | grep -o "([0-9.]*" | tr -d '('; }
tg() { AIL_THREADS=$2 "$WORK/ail-llm-$1" "$3" "Write a haiku about the sea." -n 64 --act 8 --no-lookup 2>&1 | grep -o "generated [0-9]* tok in [0-9]* ms ([0-9.]*" | grep -o "([0-9.]*" | tr -d '('; }
lb() { "$LB" -m "$3" -t "$1" -p "$2" -n "$4" -r 1 -o csv 2>>"$LOG" </dev/null | tail -1 | awk -F, '{gsub(/"/,""); print $(NF-1)}'; }
best() { printf "%s\n" "$@" | grep -v '^$' | sort -g | tail -1; }
ratio() { awk -v x="$1" -v y="$2" 'BEGIN{if(y>0 && x>0) printf "%.2f", x/y; else printf "-"}'; }
{
  echo "# Qwen2.5 1.5B I-quants on the CPU, $(hostname -s), $(date -u +%Y-%m-%dT%H%MZ)"
  echo
  echo "without = Ail-LLM $LLM_REF on AIL $AIL_WITHOUT; with = the same on AIL $AIL_WITH (ARM64 run kernels, PR 2744);"
  echo "llama = llama.cpp CPU ($LB). --act 8 --no-lookup. tok/s, best of $ROUNDS interleaved. Prompt 396 tokens, decode 64."
  echo
  echo "| format | threads | prompt without | prompt with | prompt llama | with/llama | decode with | decode llama | decode with/llama | logits |"
  echo "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"
} > "$OUT"
for f in $FMTS; do
  M="$WORK/models/q-$f.gguf"; [ -f "$M" ] || { say "no $f"; continue; }
  for b in without with; do AIL_THREADS=4 "$WORK/ail-llm-$b" "$M" x --prompt-file "$PROMPT" -n 2 --act 8 --no-lookup --logits "$WORK/lg-$b.bin" >/dev/null 2>>"$LOG"; done
  same=$(cmp -s "$WORK/lg-without.bin" "$WORK/lg-with.bin" && echo same || echo DIFFER)
  pp with 4 "$M" >/dev/null  # warm the file
  for t in 1 4; do
    A=(); B=(); L=(); D=(); E=()
    for r in $(seq "$ROUNDS"); do
      quiet
      A+=("$(pp without $t "$M")"); B+=("$(pp with $t "$M")"); L+=("$(lb $t 396 "$M" 0)")
      D+=("$(tg with $t "$M")"); E+=("$(lb $t 0 "$M" 64)")
    done
    a=$(best "${A[@]}"); b=$(best "${B[@]}"); l=$(best "${L[@]}"); d=$(best "${D[@]}"); e=$(best "${E[@]}")
    say "$f t$t prompt without ${A[*]} with ${B[*]} llama ${L[*]} decode with ${D[*]} llama ${E[*]}"
    echo "| $f | $t | $a | $b | $l | $(ratio "$b" "$l") | $d | $e | $(ratio "$d" "$e") | $same |" >> "$OUT"
  done
done
echo; cat "$OUT"
