#!/usr/bin/env bash
# Lane ace-lm-gpu, Mac job (mac-final.sh: the branch alone by default, RACE="new"; RACE="ace main new" for all three): the song planner (ACE-Step 5 Hz LM) as the engine runs it for Final mode,
# acestep.cpp `ace-lm --device MTL0 --max-seq 4096` with GGML_METAL_F32_ACT=1, against
# `ail-llm ace-lm` with the same flags (its GPU plan, gq3). Same request, same seeds, a 3-min song
# (900 codes) and a 30 s one. Prints phase-1/phase-2 prefill and decode times, total, peak memory,
# and ail-llm's two-stream step time (AIL_LLM_ACE_BENCH) and CPU/GPU logit check (AIL_LLM_ACE_CHECK).
# Quiet-Mac rule: waits for no mac-gate and load < 3; models copied to the internal disk; two runs each.
# Builds two ail-llm heads: main ("main") and the lane's branch ("new", BRANCH). For the branch it also
# times its product forms one by one (AIL_LLM_G3_Q6=item|b, AIL_LLM_G3_PREFILL=rows|gemm) with the CPU check.
# MODELS_LM: planners to run (default "4B 0.6B").
# BUILD_ONLY=1: build and stop (book it with the compiler's memory). SKIP_BUILD=1: use that build, time only.
set -uo pipefail
ENGINE="${ENGINE:-$HOME/Documents/Projects/music/engine}"
WORK="${WORK:-$HOME/ail-train-work/ace-lm}"
BRANCH="${BRANCH:-claude/project-thread-fubf24}"
MODELS_LM="${MODELS_LM:-4B 0.6B}"
CASES="${CASES:-d180 d30}"
BUILD_ONLY="${BUILD_ONLY:-0}"; SKIP_BUILD="${SKIP_BUILD:-0}"
[ "$BUILD_ONLY" = 1 ] && MODELS_LM=""
STAMP="$(date -u +%Y%m%dT%H%MZ)"
RES="$WORK/results-$STAMP"
mkdir -p "$WORK" "$RES"
log() { echo "[$(date +%T)] $*" | tee -a "$RES/summary.txt"; }
quiet() {
    while pgrep -f mac-gate >/dev/null || [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -ge 3 ]; do
        log "waiting for a quiet Mac (gate running or load >= 3)"; sleep 60
    done
}

LM="$(find "$ENGINE" -maxdepth 4 -type f -name ace-lm -perm -u+x 2>/dev/null | head -1)"
[ -n "$LM" ] || { log "no ace-lm under $ENGINE"; exit 1; }
log "acestep.cpp ace-lm: $LM"

MOD="$WORK/models"; mkdir -p "$MOD"
SRC="$ENGINE/models/gguf"
for sz in $MODELS_LM; do
    f="$(cd "$SRC" && ls | grep -E -- "-lm-${sz}-.*\.gguf$" | head -1)"
    [ -n "$f" ] || { log "no ${sz} planner in $SRC: $(ls "$SRC" | tr '\n' ' ')"; exit 1; }
    if [ ! -f "$MOD/$f" ]; then
        free_gb=$(df -g "$HOME" | awk 'NR==2{print $4}')
        if [ "$free_gb" -lt 14 ]; then log "only ${free_gb} GB free; not copying $f"; exit 1; fi
        log "copying $f to the internal disk"; cp "$SRC/$f" "$MOD/$f"
    fi
    echo "$sz $f" >> "$RES/models.txt"
done

build() { # ref dir
    if [ "$SKIP_BUILD" = 1 ]; then
        [ -x "$2/build/ail-llm" ] || { log "SKIP_BUILD=1 but no $2/build/ail-llm"; exit 1; }
        log "ail-llm $1: using the build at $(git -C "$2" rev-parse --short HEAD)"; return
    fi
    rm -f "$2/build/ail-llm"
    if [ ! -d "$2/.git" ]; then git clone -q https://github.com/kksimp/Ail-LLM "$2"; fi
    git -C "$2" fetch -q origin "$1" && git -C "$2" checkout -q --detach FETCH_HEAD
    log "ail-llm $1 at $(git -C "$2" rev-parse --short HEAD), AIL $(cut -c1-9 "$2/.ail-version")"
    (cd "$2" && ./run.sh build) >"$RES/build-$(basename "$2").log" 2>&1 || { log "build of $1 failed: $(tail -5 "$RES/build-$(basename "$2").log")"; exit 1; }
}
RACE="${RACE:-new}"
case " $RACE " in *" main "*) build main "$WORK/Ail-LLM";; esac
build "$BRANCH" "$WORK/Ail-LLM-new"
[ "$BUILD_ONLY" = 1 ] && { log "built, not timed (BUILD_ONLY=1)"; exit 0; }
MAIN="$WORK/Ail-LLM/build/ail-llm"
OURS="$WORK/Ail-LLM-new/build/ail-llm"

# The request: a 3-verse/2-chorus song as lyric2req writes it (caption, lyrics, duration; tempo,
# key and metre left for the planner to fill, as in a real render).
mkreq() { # dir lmfile duration
python3 - "$1" "$2" "$3" <<'PY'
import json, os, sys
d, lm, dur = sys.argv[1], sys.argv[2], float(sys.argv[3])
os.makedirs(d, exist_ok=True)
v = ["Walking down the open road", "Sunlight on my face", "Every mile a little story", "Every turn a brand new place"]
c = ["We are running free tonight", "Nothing in our way", "Hold the moment, hold the light", "We were born to stay"]
b = ["When the city lights go under", "And the radio goes still", "I can hear the distant thunder", "Rolling over every hill"]
lyr = "\n".join(["[verse]"] + v + ["", "[chorus]"] + c + ["", "[verse]"] + b + ["", "[chorus]"] + c + ["", "[bridge]"] + v[:2] + b[:2] + ["", "[chorus]"] + c)
r = {"caption": "Upbeat indie pop with bright electric guitars, punchy drums and a catchy female vocal",
     "lyrics": lyr, "duration": dur, "vocal_language": "en", "lm_model": lm,
     "seed": 42, "lm_seed": 42, "lm_temperature": 0.85, "lm_cfg_scale": 2.0, "lm_top_p": 0.9}
json.dump(r, open(os.path.join(d, "request.json"), "w"), indent=1)
PY
}
summ() { # log
    grep -E '\[LM-Phase1\] (Prefill|Decode)|\[LM-Phase2\] (Prefill|Decode)|\[Ace-LM\] (Total|GPU plan|phase|Loaded)|FATAL|Fail|rror' "$1" | sed 's/^/    /'
    echo "    wall $(grep -E ' real ' "$1" | awk '{print $1}') s, peak $(grep 'maximum resident' "$1" | awk '{print int($1/1048576)}') MB, codes $(python3 -c "import json,sys;print(len([c for c in json.load(open(sys.argv[1])).get('audio_codes','').split(',') if c.strip()]))" "$2" 2>/dev/null)"
}

while read -r sz f; do
    for c in $CASES; do
        dur="${c#d}"
        for who in ace main new; do mkreq "$RES/$sz-$c-$who" "$f" "$dur"; done
        for run in 1 2; do
            case " $RACE " in *" ace "*) ;; *) false;; esac && { quiet; rm -f "$RES/$sz-$c-ace/request0.json"
            GGML_METAL_F32_ACT=1 /usr/bin/time -l "$LM" --models "$MOD" --request "$RES/$sz-$c-ace/request.json" --device MTL0 --max-seq 4096 </dev/null >"$RES/$sz-$c-ace-$run.log" 2>&1
            log "$sz $c acestep.cpp Metal run $run:"; summ "$RES/$sz-$c-ace-$run.log" "$RES/$sz-$c-ace/request0.json" | tee -a "$RES/summary.txt"; }
            for who in $RACE; do
                [ "$who" = ace ] && continue
                bin="$MAIN"; [ "$who" = new ] && bin="$OURS"
                quiet; rm -f "$RES/$sz-$c-$who/request0.json"
                /usr/bin/time -l "$bin" ace-lm --models "$MOD" --request "$RES/$sz-$c-$who/request.json" --device MTL0 --max-seq 4096 </dev/null >"$RES/$sz-$c-$who-$run.log" 2>&1
                log "$sz $c ail-llm $who MTL0 run $run:"; summ "$RES/$sz-$c-$who-$run.log" "$RES/$sz-$c-$who/request0.json" | tee -a "$RES/summary.txt"
            done
        done
    done
    for v in "item gemm 1 head f32" "b gemm 1 head f32"; do set -- $v; q6=$1; pf=$2; fu=$3; at=$4; kv=$5
        quiet
        AIL_LLM_G3_Q6=$q6 AIL_LLM_G3_PREFILL=$pf AIL_LLM_G3_FUSE=$fu AIL_LLM_G3_ATTN=$at AIL_LLM_G3_KV=$kv AIL_LLM_ACE_CHECK=100 "$OURS" ace-lm --models "$MOD" --request "$RES/$sz-d30-new/request.json" --device MTL0 </dev/null >"$RES/$sz-check-$q6-$pf-$fu-$at-$kv.log" 2>&1
        log "$sz Q6=$q6 prefill=$pf fuse=$fu attn=$at kv=$kv $(grep -E 'check:|Fail|rror' "$RES/$sz-check-$q6-$pf-$fu-$at-$kv.log" | tr '\n' ' ')"
        quiet
        AIL_LLM_G3_Q6=$q6 AIL_LLM_G3_PREFILL=$pf AIL_LLM_G3_FUSE=$fu AIL_LLM_G3_ATTN=$at AIL_LLM_G3_KV=$kv AIL_LLM_ACE_BENCH=200 "$OURS" ace-lm --models "$MOD" --request "$RES/$sz-d30-new/request.json" --device MTL0 </dev/null >"$RES/$sz-bench-$q6-$pf-$fu-$at-$kv.log" 2>&1
        log "$sz Q6=$q6 prefill=$pf fuse=$fu attn=$at kv=$kv $(grep -E 'bench:|weights ready|Fail|rror' "$RES/$sz-bench-$q6-$pf-$fu-$at-$kv.log" | tr '\n' ' ')"
    done
done < "$RES/models.txt"
log "done: $RES"
cat "$RES/summary.txt"
