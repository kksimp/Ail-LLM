#!/bin/bash
# The made-up files of the GPU plans' kinds (tools/tiny_gguf.py): is the GPU's greedy text the exact CPU mode's?
#
#   tools/gpu_kinds.sh AIL_LLM QWEN35_08B.gguf [-s SEEDS] [KIND ...]
#
# AIL_LLM is the program, the GGUF file gives the tokenizer. Each kind is made once for every seed of SEEDS (default "1 2"), run on a
# short and a long prompt, and deleted. Without a graphics card: AIL_GPU=vulkan AIL_GPU_VK_SPLIT=1 and Mesa's software driver. Needs
# python3 with numpy and llama.cpp's gguf-py (GGUF_PY). Every expert is used, because random weights leave routers near ties where the
# last bit of a sum picks another expert.
set -u
here=$(cd "$(dirname "$0")" && pwd)
[ $# -ge 2 ] || { sed -n '4p' "$0" | cut -c5-; exit 2; }
exe=$1 vocab=$2; shift 2
seeds="1 2"
[ "${1:-}" = -s ] && { seeds=$2; shift 2; }
# A kind and what makes its heads 32 wide and its experts all used.
kinds=("$@")
[ $# -gt 0 ] || kinds=(aion bailingmoe3 beam bienenelfe1 deepseek32 deepseek4 deepseek41 dots3note ergo ernie5_5 glm-dsa glm5-next graniteswitch grok
    hrm_text hy_v4 hy_v4_flash inkling2 inkling2_loop kimi-k3 kimi-k31 kimi-linear llama4 mallard maple maxwell-moe metis16 minimax-01 minimax-m3
    mistral-large4 muse-spark nemochonk olala quokka qwen4exp raon1 raon1nano ricursive sensenova_loop talkie xing4_0)
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
long=$(head -c 900 "$here/../README.md")
bad=0
for k in "${kinds[@]}"; do
    case $k in
        # Files of their own sizes.
        ernie5_5 | inkling2 | inkling2_loop | mallard | maxwell-moe | metis16 | nemochonk | olala | quokka | raon1nano | sensenova_loop) size=() ;;
        aion | beam | hrm_text | talkie | graniteswitch) size=(--size hd=32) ;;
        bienenelfe1 | ergo | grok | llama4 | maple | muse-spark | qwen4exp | ricursive) size=(--size hd=32,used=8) ;;
        *) size=(--size used=8) ;;
    esac
    same=0 all=0 note=
    for s in $seeds; do
        python3 "$here/tiny_gguf.py" "$k" "$tmp/m.gguf" "$vocab" "${size[@]}" --seed "$s" > "$tmp/make" 2>&1 ||
            { note="not made: $(tail -n 1 "$tmp/make")"; continue; }
        for p in "Once upon a time there was a small boat that" "$long"; do
            all=$((all + 1))
            "$exe" "$tmp/m.gguf" "$p" -n 24 --temp 0 --no-lookup --gpu-token off --act exact > "$tmp/c" 2> /dev/null
            "$exe" "$tmp/m.gguf" "$p" -n 24 --temp 0 --no-lookup --gpu-token hyb --gpu-ctx 2048 > "$tmp/g" 2> "$tmp/e"
            if grep -q "not run" "$tmp/e"; then
                note=$(grep "not run" "$tmp/e" | head -n 1)
            elif [ -s "$tmp/c" ] && cmp -s "$tmp/c" "$tmp/g"; then
                same=$((same + 1))
            fi
        done
        rm -f "$tmp/m.gguf"
    done
    [ $same = $all ] && [ $all -gt 0 ] || bad=$((bad + 1))
    echo "$k: $same of $all texts equal${note:+ ($note)}"
done
[ $bad = 0 ] && echo "every kind gives the CPU's text" || { echo "$bad kinds do not"; exit 1; }
