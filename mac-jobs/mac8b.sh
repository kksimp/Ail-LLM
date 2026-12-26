#!/bin/bash
# A model larger than the Mac's free memory: layers held (Ail-LLM 732) against the system alone.
#   macshare run --project ail-llm --purpose "8B model in 8 GB, layers held or not" --cpu 4 --mem 6500 --minutes 40 --quiet -- \
#     bash mac8b.sh AIL_LLM MODEL.gguf OUT_DIR [LLAMA_CLI]
# AIL_LLM: the program built from Ail-LLM 732. MODEL: an 8B Q4_K_M file (4.9 GB) on the INTERNAL disk. Writes only OUT_DIR.
set -u
bin=$1; model=$2; out=$3; llama=${4:-}
rounds=${ROUNDS:-2}; n=${N:-12}
[ -x "$bin" ] || { echo "no program at $bin"; exit 1; }
[ -r "$model" ] || { echo "no model at $model"; exit 1; }
case "$model" in /Volumes/*) echo "the model has to be on the internal disk"; exit 1;; esac
if pgrep -xq Discord; then echo "Discord is open: not now"; exit 1; fi
mkdir -p "$out"; log=$out/mac8b-$(date -u +%Y%m%dT%H%MZ).txt
prompt='Explain in one short paragraph why the sky is blue during the day and red in the evening.'
swap() { sysctl -n vm.swapusage; }
one() { # NAME COMMAND...: one run, its numbers on one line
  name=$1; shift; t=$out/run.tmp
  /usr/bin/time -l perl -e 'alarm shift; exec @ARGV' 300 "$@" < /dev/null > "$t" 2>&1; rc=$?
  { echo "== $name rc $rc"
    [ $rc = 0 ] || tail -5 "$t"
    grep -aoE 'prompt [0-9]+ tok in [0-9]+ ms \([0-9.]+ tok/s\)|generated [0-9]+ tok in [0-9]+ ms \([0-9.]+ tok/s\)|first token at [0-9]+ ms|Prompt: [0-9.]+ t/s \| Generation: [0-9.]+ t/s' "$t"
    grep -aE '^ids' "$t"
    grep -E ' real|maximum resident|page reclaims|page faults|swaps|peak memory' "$t"
    echo "swap: $(swap)"; } | tee -a "$log"
  rm -f "$t"
}
ours() { k=$1; shift; one "held: ${k:-by itself}" env AIL_THREADS=4 AIL_LLM_IGNORE_EOS=1 ${k:+AIL_LLM_KEEP=$k} "$@"; }
{ sw_vers; sysctl -n machdep.cpu.brand_string hw.memsize; uptime; echo "swap: $(swap)"; vm_stat | head -8; ls -l "$model"; shasum -a 256 "$bin"; } | tee "$log"
for r in $(seq "$rounds"); do
  # Every other round the other way round; "" is what the program does by itself.
  order=("" 0 3000 4000); [ $((r % 2)) = 0 ] && order=(4000 3000 0 "")
  for k in "${order[@]}"; do ours "$k" "$bin" "$model" "$prompt" --chat --act 8 --no-lookup -n "$n"; sleep 5; done
  [ -n "$llama" ] && one "llama.cpp, CPU" "$llama" -m "$model" -p "$prompt" -n "$n" -t 4 -ngl 0 -st --simple-io --no-warmup -c 512 -np 1 --temp 0 --ignore-eos
done
echo "done: $log"
