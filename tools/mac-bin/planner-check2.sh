#!/usr/bin/env bash
# PR 502's last check: the planner's Metal logits against the CPU at several prompt lengths (AIL_LLM_ACE_CHECK).
# 66 and 130 leave a last pass of two tokens (passes of 64), the case fixed last.
#   BIN=/path/to/ail-llm [SIZES="0.6B"] [NS="66 130 200 1000"] bash planner-check2.sh
# Book: 4 cores, 2000 MB (0.6B) or 4800 MB (4B), 8 minutes, GPU. Not a timing. Deletes nothing, copies no model.
set -uo pipefail
B="${BIN:?set BIN}"; W="$HOME/ail-train-work/ace-lm"; MOD="${MOD:-$W/models}"
RES="$W/check2-$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$RES"; OUT="$RES/result.txt"
say() { echo "$*" | tee -a "$OUT"; }
say "binary $(shasum -a 256 "$B" | cut -c1-12), $(sysctl -n machdep.cpu.brand_string), $(date -u), load $(sysctl -n vm.loadavg)"
bad=0
for sz in ${SIZES:-0.6B}; do
    m="$(cd "$MOD" && ls | grep -E "^acestep-5Hz-lm-$sz-Q[0-9A-Z_]*\.gguf$" | head -1)"
    [ -n "$m" ] || { say "no $sz planner in $MOD"; exit 1; }
    for n in ${NS:-66 130 200 1000}; do
        if pgrep -x Discord >/dev/null; then say "Discord is open, stopping"; exit 1; fi
        d="$RES/$sz-$n"; mkdir -p "$d"
        python3 - "$d/request.json" "$m" <<'P'
import json, sys
verse = ["Walking down the open road", "Sunlight on my face", "Every mile a little story", "Every turn a brand new place"]
chorus = ["We are running free tonight", "Nothing in our way", "Hold the moment, hold the light", "We were born to stay"]
lines = []
for i in range(1, 17):
    lines += ["[verse %d]" % i] + ["%s, number %d" % (l, i * 7 + k) for k, l in enumerate(verse)] + ["", "[chorus]"] + chorus + [""]
json.dump({"caption": "Upbeat indie pop with bright electric guitars, punchy drums and a catchy female vocal", "lyrics": "\n".join(lines), "duration": 30.0,
    "vocal_language": "en", "lm_model": sys.argv[2], "seed": 42, "lm_seed": 42, "lm_temperature": 0.85, "lm_cfg_scale": 2.0, "lm_top_p": 0.9}, open(sys.argv[1], "w"))
P
        AIL_LLM_ACE_CHECK=$n "$B" ace-lm --models "$MOD" --request "$d/request.json" --device MTL0 --max-seq 4096 </dev/null >"$d/log.txt" 2>&1; rc=$?
        say "== $sz asked $n, exit $rc"
        grep -E "check:|not used|rror" "$d/log.txt" | tee -a "$OUT"
        python3 - "$d/log.txt" "$n" <<'P' | tee -a "$OUT"
import re, sys
t = open(sys.argv[1], errors="replace").read()
r = re.findall(r"check: (.*?), max \|cpu - gpu\| ([\d.]+), argmax cpu (\d+) gpu (\d+)", t)
k = re.search(r"check: (\d+) tokens", t)
ok = len(r) == 5 and all(a == b for _, _, a, b in r) and "not used" not in t and k is not None and k.group(1) == sys.argv[2]
print("  %s: %d checks, %s tokens read, largest difference %s" % ("PASS" if ok else "LOOK", len(r), k.group(1) if k else "?", max([float(x[1]) for x in r] or [-1])))
P
    done
done
grep -q LOOK "$OUT" && bad=1
say "done: $RES, $([ $bad = 0 ] && echo 'every check passed' || echo 'see the LOOK lines')"
exit $bad
