#!/usr/bin/env bash
# Planner on the RTX 3070, round 6 (WSL2, about 12 min, GPU after one build of about 4 min): the planner with its Q6_K
# weights repacked for NVIDIA, a leaner start and token choice , the new attention kernel, half-precision and shared caches (nv6.bundle) on the AIL of seed 2026.12.22a. Numbers against the CPU, a step's time with
# parts left out, then a 3-minute Final plan against acestep.cpp, in turn, 3 rounds.
# Works in $WORK only: a checkout (Ail-LLM-nv) and a results folder. Installs nothing.
set -uo pipefail
WORK="${WORK:-$HOME/ail-work/ace-lm-gpu}"
HERE="$(cd "$(dirname "$0")" && pwd)"
SHA="34b0257cd47a94e14f85dc17cc7ab0d1d5cb80b8"
NEWAIL=8c04a30e881b294a6bf4b7516f6e26e1b1d2bd6c
RES="$WORK/r6-$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$RES"
export AIL_FIX=0 AIL_GPU=cuda
OLD="$WORK/Ail-LLM-new"; NEW="$WORK/Ail-LLM-nv"
echo "card: $(nvidia-smi --query-gpu=name,driver_version,memory.used,utilization.gpu --format=csv,noheader 2>/dev/null || true)"
[ -d "$NEW" ] || git clone -q "$OLD" "$NEW"
git -C "$NEW" remote set-url origin "$(git -C "$OLD" remote get-url origin)"
git -C "$NEW" fetch -q origin claude/project-thread-fubf24 || git -C "$NEW" fetch -q origin main
git -C "$NEW" fetch -q "$HERE/nv6.bundle" planner-nv && git -C "$NEW" checkout -q -f --detach "$SHA" || { echo "no $SHA"; exit 1; }
echo "$NEWAIL" > "$NEW/.ail-version"
[ -d "$NEW/.ail-src" ] || { [ -d "$WORK/Ail-LLM-ailmain/.ail-src" ] && cp -r "$WORK/Ail-LLM-ailmain/.ail-src" "$NEW/.ail-src"; }
(cd "$NEW" && ./run.sh build) >"$RES/build.log" 2>&1 || { echo "build failed"; tail -5 "$RES/build.log"; exit 1; }
B="$NEW/build/ail-llm"
REQ="$(ls -d "$WORK"/results-*/probe/request.json | tail -1)"
check() { # name [env...]
    local n="$1"; shift
    env "$@" AIL_LLM_ACE_CHECK=300 timeout 600 "$B" ace-lm --models "$WORK/models" --request "$REQ" --device CUDA0 </dev/null >"$RES/check-$n.log" 2>&1
    echo "check $n:"; grep -E 'check:|not used|Fail|rror|trap' "$RES/check-$n.log" | cut -c1-300 | sed 's/.*check: /  /'
}
check half A=1
grep -q trap "$RES/check-half.log" && { echo "our side traps: stopping"; exit 1; }
bench() { # name [env...]
    local n="$1"; shift
    env "$@" AIL_LLM_ACE_BENCH=100 timeout 300 "$B" ace-lm --models "$WORK/models" --request "$REQ" --device CUDA0 </dev/null >"$RES/$n.log" 2>&1
    echo "$n: $(grep -E 'bench:|Fail|rror|trap' "$RES/$n.log" | cut -c1-300 | sed 's/.*bench: //' | tr '\n' ';')"
}
for i in 1 2; do bench "half-$i" A=1; bench "single-$i" AIL_LLM_G3_KV=f32; done
for k in "nv attn" "nv attn pass" "nv gemm" g3_prep_h; do bench "without ${k}" "AIL_LLM_G3_SKIP=$k"; done
env AIL_GPU_CU_TIMING=1 AIL_LLM_ACE_BENCH=20 timeout 300 "$B" ace-lm --models "$WORK/models" --request "$REQ" --device CUDA0 </dev/null >"$RES/timing.log" 2>&1
echo "one step's launches (no graphs):"; grep "cuda run" "$RES/timing.log" | tail -2
ACELM="$WORK/acestep.cpp/build-cuda/ace-lm"
python3 - "$RES/race" <<'PY'
import json, os, sys
d = sys.argv[1]; os.makedirs(d, exist_ok=True)
v = ["Walking down the open road", "Sunlight on my face", "Every mile a little story", "Every turn a brand new place"]
c = ["We are running free tonight", "Nothing in our way", "Hold the moment, hold the light", "We were born to stay"]
b = ["When the city lights go under", "And the radio goes still", "I can hear the distant thunder", "Rolling over every hill"]
lyr = "\n".join(["[verse]"] + v + ["", "[chorus]"] + c + ["", "[verse]"] + b + ["", "[chorus]"] + c + ["", "[bridge]"] + v[:2] + b[:2] + ["", "[chorus]"] + c)
r = {"caption": "Upbeat indie pop with bright electric guitars, punchy drums and a catchy female vocal",
     "lyrics": lyr, "duration": 180.0, "vocal_language": "en", "lm_model": "acestep-5Hz-lm-4B-Q6_K.gguf",
     "seed": 42, "lm_seed": 42, "lm_temperature": 0.85, "lm_cfg_scale": 2.0, "lm_top_p": 0.9}
json.dump(r, open(os.path.join(d, "request.json"), "w"), indent=1)
PY
for run in 1 2 3; do
    for who in ace half single; do
        case $who in ace) [ -x "$ACELM" ] || continue; cmd=("$ACELM");; half|single) cmd=("$B" ace-lm);; esac
        rm -f "$RES/race/request0.json"
        kv=; [ $who = single ] && kv=f32
        AIL_LLM_G3_KV=$kv /usr/bin/time -v timeout 600 "${cmd[@]}" --models "$WORK/models" --request "$RES/race/request.json" --device CUDA0 --max-seq 4096 </dev/null >"$RES/race-$who-$run.log" 2>&1
        echo "3-min $who run $run: wall $(grep -m1 'Elapsed (wall' "$RES/race-$who-$run.log" | awk '{print $NF}'), peak $(grep -m1 'Maximum resident' "$RES/race-$who-$run.log" | awk '{print int($NF/1024)}') MB, plan $(sha256sum "$RES/race/request0.json" 2>/dev/null | cut -c1-8)"
        grep -E 'Load|weights ready|caches in|\[LM-Phase1\] (Prefill|Decode)|\[LM-Phase2\] (Prefill|Decode)|in the model|codes$|Total|FATAL|Fail|trap' "$RES/race-$who-$run.log" | cut -c1-300 | sed 's/^/    /'
    done
done
echo "logs: $RES"
