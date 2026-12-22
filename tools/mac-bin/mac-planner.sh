#!/usr/bin/env bash
# Song planner on the Mac's GPU, one script for both models: the Draft one (0.6B) and the Final one (4B).
# Parts (PARTS="race sweep"; each can be booked alone):
#   check  SAFE only, short: its Metal logits against the CPU, then one 3-min plan of OLD and of SAFE. PR 502 waits for it.
#   race   a 3-min and a 30-s plan as the app runs them: acestep.cpp, ail-llm main (OLD), PR 502 (SAFE), the new
#          step kernels (NEW), in turn, ROUNDS rounds.
#   sweep  NEW only: each switch's step time (two streams at positions 0 and 1000, one stream with the whole head),
#          after a check of the logits against the CPU for each. SWEEP_ROUNDS rounds in turn.
# NEW is commit de1d1e14 (planner-new.bundle here until its branch is pushed), SAFE ca6524b6.
# Binaries: OLD=, SAFE=, NEW= paths of built ail-llm; with BUILD=1 the script builds them from REF_* in $WORK first
# (7500 MB, no GPU; book it apart with PARTS=""). Models: MODELS_LM="0.6B 4B" from MOD (internal disk) or copied there.
# Stops before a copy that would leave under 10 GB free. Deletes nothing.
set -uo pipefail
ENGINE="${ENGINE:-$HOME/Documents/Projects/music/engine}"
WORK="${WORK:-$HOME/ail-train-work/ace-lm}"
MOD="${MOD:-$WORK/models}"
MODELS_LM="${MODELS_LM-0.6B 4B}"
PARTS="${PARTS-race sweep}"
ROUNDS="${ROUNDS:-3}"
SWEEP_ROUNDS="${SWEEP_ROUNDS:-2}"
CASES="${CASES:-180 30}"
REF_OLD="${REF_OLD:-main}"
REF_SAFE="${REF_SAFE:-ca6524b61083441dca6456b5d3fc3d6309bc9a86}"
REF_NEW="${REF_NEW:-claude/project-thread-fubf24}"
RES="$WORK/results-$(date -u +%Y%m%dT%H%MZ)"
mkdir -p "$MOD" "$RES"
log() { echo "[$(date +%T)] $*" | tee -a "$RES/summary.txt"; }
quiet() {
    while pgrep -f mac-gate >/dev/null || [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -ge 3 ]; do
        log "waiting for a quiet Mac"; sleep 30
    done
}
build() { # ref dir
    [ -d "$2/.git" ] || git clone -q https://github.com/kksimp/Ail-LLM "$2"
    git -C "$2" fetch -q origin "$1" && git -C "$2" checkout -q --detach FETCH_HEAD || exit 1
    (cd "$2" && ./run.sh build) >"$RES/build-$(basename "$2").log" 2>&1 || { log "build of $1 failed"; tail -5 "$RES/build-$(basename "$2").log"; exit 1; }
    log "$(basename "$2"): $1 at $(git -C "$2" rev-parse --short HEAD), AIL $(cut -c1-9 "$2/.ail-version")"
}
if [ "${BUILD:-0}" = 1 ]; then
    build "$REF_OLD" "$WORK/planner-old"; build "$REF_SAFE" "$WORK/planner-safe"; build "$REF_NEW" "$WORK/planner-new"
fi
OLD="${OLD:-$WORK/planner-old/build/ail-llm}"
SAFE="${SAFE:-$WORK/planner-safe/build/ail-llm}"
NEW="${NEW:-$WORK/planner-new/build/ail-llm}"
[ -n "$PARTS" ] || exit 0
ACE="$(find "$ENGINE" -maxdepth 4 -type f -name ace-lm -perm -u+x 2>/dev/null | head -1)"
bins=(); case " $PARTS " in *" race "*|*" sweep "*) bins+=("$NEW");; esac; case " $PARTS " in *" race "*) bins+=("$ACE");; esac
for b in ${bins[@]+"${bins[@]}"}; do [ -x "$b" ] || { log "missing binary: $b"; exit 1; }; done
case " $PARTS " in *" race "*|*" check "*) for b in "$OLD" "$SAFE"; do [ -x "$b" ] || { log "missing binary: $b"; exit 1; }; done;; esac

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
    GGML_METAL_F32_ACT=1 /usr/bin/time -l "$2" $4 --models "$MOD" --request "$d/request.json" --device MTL0 --max-seq 4096 </dev/null >"$l" 2>&1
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
SWEEP=(
    "new|"
    "old-step|AIL_LLM_G3_MV=0 AIL_LLM_G3_ATTN=head AIL_LLM_G3_ENC=wait"
    "encode-spin|AIL_LLM_G3_ENC=spin"
    "old-products|AIL_LLM_G3_MV=0"
    "old-attention|AIL_LLM_G3_ATTN=head"
    "walk8|AIL_LLM_G3_ATTN=walk8"
    "half|AIL_LLM_G3_HALF=1"
    "kv-f16|AIL_LLM_G3_KV=f16"
    "rows-2-1-2-1-4|AIL_LLM_G3_ROWS=2,1,2,1,4"
    "rows-1-2-4-2-2|AIL_LLM_G3_ROWS=1,2,4,2,2"
    "rows-4-4-4-4-1|AIL_LLM_G3_ROWS=4,4,4,4,1"
    "half-kv-f16|AIL_LLM_G3_HALF=1 AIL_LLM_G3_KV=f16"
)
for sz in $MODELS_LM; do
    f="$( (ls "$MOD"; ls "$ENGINE/models/gguf") 2>/dev/null | grep -E -- "-lm-${sz}-.*\.gguf$" | head -1)"
    [ -n "$f" ] || { log "no $sz planner found"; continue; }
    if [ ! -f "$MOD/$f" ]; then
        need=$(( $(stat -f %z "$(readlink -f "$ENGINE/models/gguf/$f" 2>/dev/null || echo "$ENGINE/models/gguf/$f")") / 1073741824 + 1 ))
        free=$(df -g "$HOME" | awk 'NR==2{print $4}')
        [ $((free - need)) -ge 10 ] || { log "$sz: $free GB free, the copy needs $need and 10 must stay; skipped"; continue; }
        cp "$ENGINE/models/gguf/$f" "$MOD/$f"
    fi
    for c in $CASES; do for w in ace old safe new; do mkdir -p "$RES/$sz-$c-$w"; mkreq "$RES/$sz-$c-$w/request.json" "$f" "$c"; done; done
    case " $PARTS " in *" check "*)
        for n in 60 600; do
            AIL_LLM_ACE_CHECK=$n "$SAFE" ace-lm --models "$MOD" --request "$RES/$sz-180-safe/request.json" --device MTL0 </dev/null >"$RES/$sz-check-safe-$n.log" 2>&1
            log "$sz check safe $n tokens: $(grep -E 'check:|not used|rror' "$RES/$sz-check-safe-$n.log" | sed 's/.*check: //' | tr '\n' ';')"
        done
        plan "$sz-180s-old-check" "$OLD" "$RES/$sz-180-old" ace-lm
        plan "$sz-180s-safe-check" "$SAFE" "$RES/$sz-180-safe" ace-lm;;
    esac
    case " $PARTS " in *" sweep "*)
        r="$RES/$sz-30-new/request.json"
        for s in "${SWEEP[@]}"; do
            n="${s%%|*}"; read -ra e <<<"${s#*|}"
            env ${e[@]+"${e[@]}"} AIL_LLM_ACE_CHECK=${CHECK_N:-600} "$NEW" ace-lm --models "$MOD" --request "$r" --device MTL0 </dev/null >"$RES/$sz-check-$n.log" 2>&1
            log "$sz check $n: $(grep -E 'check:|not used|rror' "$RES/$sz-check-$n.log" | sed -E 's/.*check: //; s/max .cpu - gpu. //; s/argmax //' | tr '\n' ';')"
        done
        for k in $(seq "$SWEEP_ROUNDS"); do for s in "${SWEEP[@]}"; do
            n="${s%%|*}"; read -ra e <<<"${s#*|}"
            quiet
            env ${e[@]+"${e[@]}"} AIL_LLM_ACE_BENCH=60 "$NEW" ace-lm --models "$MOD" --request "$r" --device MTL0 </dev/null >"$RES/$sz-bench-$n-$k.log" 2>&1
            log "$sz step $n round $k: $(grep -E 'bench: [0-9]+ steps|not used|rror' "$RES/$sz-bench-$n-$k.log" | sed -E 's/.*steps of ([0-9]) streams from position ([0-9]+), ([0-9.]+) ms.*/\1 at \2: \3 ms/' | tr '\n' ';')"
        done; done;;
    esac
    case " $PARTS " in *" race "*)
        for c in $CASES; do for k in $(seq "$ROUNDS"); do
            plan "$sz-${c}s-acestep-$k" "$ACE" "$RES/$sz-$c-ace" ""
            plan "$sz-${c}s-old-$k" "$OLD" "$RES/$sz-$c-old" ace-lm
            plan "$sz-${c}s-safe-$k" "$SAFE" "$RES/$sz-$c-safe" ace-lm
            plan "$sz-${c}s-new-$k" "$NEW" "$RES/$sz-$c-new" ace-lm
        done; done;;
    esac
done
log "done: $RES"
