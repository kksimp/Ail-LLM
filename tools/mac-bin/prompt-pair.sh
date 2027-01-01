#!/bin/bash
# A prompt of more than 512 tokens with (B) and without (A) AIL PR 3709: the same Ail-LLM source (PR 838's head) built by the two AILs.
#   prompt-pair.sh WITHOUT WITH MODEL.gguf [PAIRS]
set -u
a=$1; b=$2; m=$3; n=${4:-7}
for k in 42 110; do
  p=$(python3 -c "print('The lighthouse keeper wrote down the weather, the ships and the tide every evening. ' * $k)")
  cat "$m" > /dev/null
  for i in $(seq "$n"); do for x in A B; do
    [ $x = A ] && g=$a || g=$b
    o=$(/usr/bin/time -l "$g" "$m" "$p" -n 16 --temp 0 --gpu-token stdh 2>&1 >/dev/null)
    echo "$k $i $x | $(grep -E '^load [0-9]' <<<"$o") | $(grep 'peak memory' <<<"$o") | ids $(grep '^ids' <<<"$o" | shasum | cut -c1-12) words $(grep '^ids' <<<"$o" | wc -w)"
  done; done
done
