#!/usr/bin/env bash
# The Final song planner (4B, Q6_K) on the Mac's GPU: which settings of the new weight unpacking and prompt products are
# fastest, then whole 3-min plans against acestep.cpp and main. One binary (NEW) with switches; OLD is a main build.
#   PARTS="sweep plans". sweep: per setting a check of the logits against the CPU, then a 256-token prompt and the step time
#   (two streams at positions 0 and 1000, one with the whole head), SWEEP_ROUNDS rounds in turn. A setting whose top token
#   differs from the CPU's says BAD and is left out of the rounds. plans: PLANS in turn, ROUNDS rounds; new and new-mix-cpu must give the same codes.
# Needs NEW=, OLD= (built ail-llm) and MOD= (a folder with the 4B planner, internal disk for timings). MODELS_LM="0.6B" runs the
# Draft one. Booking: GPU, quiet, 4 cores, 5000 MB, about 40 min. Copies and deletes nothing.
set -uo pipefail
ENGINE="${ENGINE:-$HOME/Documents/Projects/music/engine}"
WORK="${WORK:-$HOME/ail-train-work/ace-lm}"
MOD="${MOD:-$WORK/models}"
MODELS_LM="${MODELS_LM-4B}"
PARTS="${PARTS-sweep plans}"
ROUNDS="${ROUNDS:-2}"
SWEEP_ROUNDS="${SWEEP_ROUNDS:-2}"
RES="$WORK/sweep4b-$(date -u +%Y%m%dT%H%MZ)"
mkdir -p "$RES"
log() { echo "[$(date +%T)] $*" | tee -a "$RES/summary.txt"; }
quiet() {
    while pgrep -f mac-gate >/dev/null || [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -ge 3 ]; do
        log "waiting for a quiet Mac"; sleep 30
    done
}
ACE="$(find "$ENGINE" -maxdepth 4 -type f -name ace-lm -perm -u+x 2>/dev/null | head -1)"
for b in "${NEW:-}" "${OLD:-}"; do [ -x "$b" ] || { log "set NEW and OLD to built ail-llm"; exit 1; }; done

mkreq() { # file model duration
python3 - "$1" "$2" "$3" <<'PY'
import json, sys
v = ["Walking down the open road", "Sunlight on my face", "Every mile a little story", "Every turn a brand new place"]
c = ["We are running free tonight", "Nothing in our way", "Hold the moment, hold the light", "We were born to stay"]
b = ["When the city lights go under", "And the radio goes still", "I can hear the distant thunder", "Rolling over every hill"]
lyr = "\n".join(["[verse]"] + v + ["", "[chorus]"] + c + ["", "[verse]"] + b + ["", "[chorus]"] + c + ["", "[bridge]"] + v[:2] + b[:2] + ["", "[chorus]"] + c)
json.dump({"caption": "Upbeat indie pop with bright electric guitars, punchy drums and a catchy female vocal",
    "lyrics": lyr, "duration": float(sys.argv[3]), "vocal_language": "en", "lm_model": sys.argv[2], "seed": 42, "lm_seed": 42,
    "lm_temperature": 0.85, "lm_cfg_scale": 2.0, "lm_top_p": 0.9}, open(sys.argv[1], "w"), indent=1)
PY
}
# one plan: name, binary, "ace" or "ail"; prints one line
plan() { # tag exe dir
    local d="$3" l="$RES/$1.log"
    rm -f "$d/request0.json"
    quiet
    /usr/bin/time -l env ${EV[@]+"${EV[@]}"} GGML_METAL_F32_ACT=1 "$2" $4 --models "$MOD" --request "$d/request.json" --device MTL0 --max-seq 4096 </dev/null >"$l" 2>&1
    python3 - "$l" "$d/request0.json" "$1" <<'PY' | tee -a "$RES/summary.txt"
import json, re, sys, hashlib
t = open(sys.argv[1], errors="replace").read()
def g(p):
    m = re.search(p, t); return m.group(1) if m else "-"
try:
    c = json.load(open(sys.argv[2])).get("audio_codes", ""); n = len([x for x in c.split(",") if x.strip()]); h = hashlib.sha256(c.encode()).hexdigest()[:8]
except Exception: n, h = 0, "none"
peak = g(r"(\d+)\s+peak memory footprint")
pats = [r"Total (\d+)", r"([\d.]+) real", r"Phase1. Prefill (\d+)", r"Phase2. Prefill (\d+)", r"Phase1. Decode (\d+)", r"Phase2. Decode (\d+)",
        r"phase 1 decode: (\d+)", r"phase 2 decode: (\d+)", r"Phase1 Batch0. seed=\d+, (\d+)"]
print("%-24s total %s ms, wall %s s, prompts %s + %s, decode %s + %s ms (in model %s + %s), text %s tokens, %d codes %s, footprint %s MB"
      % ((sys.argv[3],) + tuple(g(x) for x in pats) + (n, h, int(peak) // 1048576 if peak != "-" else "-")))
for l in t.splitlines():
    if re.search(r"FATAL|rror|not used|failed", l): print("    " + l[:300])
PY
}
X6="64 64 32 hmma nopf/32 64 32 xf nopf"
SWEEP=(
    "old-unpacking|AIL_LLM_G3_BITS=0"
    "new|"
    "mix-on-cpu|AIL_LLM_G3_MIX=0"
    "kv-f16|AIL_LLM_G3_KV=f16"
    "rows-2-2-2-2-4|AIL_LLM_G3_ROWS=2,2,2,2,4"
    "rows-2-2-4-2-4|AIL_LLM_G3_ROWS=2,2,4,2,4"
    "rows-4-4-4-4-4|AIL_LLM_G3_ROWS=4,4,4,4,4"
    "half|AIL_LLM_G3_HALF=1"
    "prompt-64h-32x|AIL_LLM_G3_GEMM=$X6"
    "prompt-32f-32x|AIL_LLM_G3_GEMM=32 64 32 xf nopf/32 64 32 xf nopf"
    "prompt-64h-64h|AIL_LLM_G3_GEMM=64 64 32 hmma nopf/64 64 32 hmma nopf"
    "prompt-64h-32x-128|AIL_LLM_G3_GEMM=$X6;AIL_LLM_G3_PT=128"
)
PLANS=(
    "main|OLD|"
    "new|NEW|"
    "new-mix-cpu|NEW|AIL_LLM_G3_MIX=0"
    "new-prompt|NEW|AIL_LLM_G3_GEMM=$X6"
    "new-prompt-f16|NEW|AIL_LLM_G3_GEMM=$X6;AIL_LLM_G3_KV=f16"
)
split() { IFS=';' read -ra e <<<"$1"; }
for sz in $MODELS_LM; do
    f="$(ls "$MOD" 2>/dev/null | grep -E -- "-lm-${sz}-.*\.gguf$" | head -1)"
    [ -n "$f" ] || { log "no $sz planner in $MOD"; continue; }
    r="$RES/$sz-sweep/request.json"; mkdir -p "$RES/$sz-sweep"; mkreq "$r" "$f" 30
    case " $PARTS " in *" sweep "*)
        ok=()
        for s in "${SWEEP[@]}"; do
            n="${s%%|*}"; split "${s#*|}"; l="$RES/$sz-check-$n.log"
            env ${e[@]+"${e[@]}"} AIL_LLM_ACE_CHECK=${CHECK_N:-130} "$NEW" ace-lm --models "$MOD" --request "$r" --device MTL0 </dev/null 2>&1 | head -c 200000 >"$l"
            v="$(awk '/argmax/{c++; for(i=1;i<=NF;i++){if($i=="cpu"&&$(i-1)=="argmax")a=$(i+1); if($i=="gpu"&&$(i-2)=="cpu")b=$(i+1)}; if(a!=b)d++} /DIFFERS/{d++} END{print (c==5&&!d)?"ok":"BAD"}' "$l")"
            [ "$v" = ok ] && ok+=("$s")
            log "$sz check $n $v: $(grep -E 'check:|DIFFERS|not used|rror|assert' "$l" | cut -c1-200 | sed -E 's/.*check: //; s/max .cpu - gpu. //; s/argmax //' | tr '\n' ';')"
        done
        for k in $(seq "$SWEEP_ROUNDS"); do for s in ${ok[@]+"${ok[@]}"}; do
            n="${s%%|*}"; split "${s#*|}"; l="$RES/$sz-bench-$n-$k.log"
            quiet
            env ${e[@]+"${e[@]}"} AIL_LLM_ACE_BENCH=60 "$NEW" ace-lm --models "$MOD" --request "$r" --device MTL0 </dev/null 2>&1 | head -c 200000 >"$l"
            log "$sz step $n round $k: $(grep -E 'bench: (prompt|[0-9]+ steps)|not used|rror' "$l" | cut -c1-200 | sed -E 's/.*steps of ([0-9]) streams from position ([0-9]+), ([0-9.]+) ms.*/\1 at \2: \3 ms/; s/.*prompt of 256 tokens ([0-9.]+) ms.*/prompt \1 ms/' | tr '\n' ';')"
        done; done;;
    esac
    case " $PARTS " in *" plans "*)
        for k in $(seq "$ROUNDS"); do
            d="$RES/$sz-ace"; mkdir -p "$d"; mkreq "$d/request.json" "$f" 180
            EV=(); [ -n "$ACE" ] && plan "$sz-180s-acestep-$k" "$ACE" "$d" ""
            for s in "${PLANS[@]}"; do
                IFS='|' read -r n b v <<<"$s"; split "$v"; d="$RES/$sz-$n"; mkdir -p "$d"; mkreq "$d/request.json" "$f" 180
                EV=(${e[@]+"${e[@]}"}); plan "$sz-180s-$n-$k" "${!b}" "$d" ace-lm
            done
        done;;
    esac
done
log "done: $RES"
