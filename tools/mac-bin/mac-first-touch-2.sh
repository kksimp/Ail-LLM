#!/usr/bin/env bash
# Mac job: why is the GPU's first use of a model's weights slow, and does warming them during the text encoder help?
# Lane moe-cpu. Part 1: a small probe on the music DiT's own file, 10 ways to prepare the pages, each in a new process.
# Part 2: whole 30 s Draft songs with ail-llm's switch AIL_ACE_GPU_WARM (off, touch, early, twice, and with
# residency sets keep, earlykeep), 3 rounds in changing order.
# Nothing is built or downloaded; text results only.
#   PROBE=<gpu-touch-mac> LLM=<ail-llm binary> bash mac-first-touch.sh
# Booking: 4 cores, 6000 MB, 20 minutes, GPU YES, quiet YES.  Result: ~/ail-train-work/first-touch/result.md (also printed).
set -uo pipefail
w="$HOME/ail-train-work/first-touch"; mkdir -p "$w"; cd "$w"
: "${PROBE:?set PROBE}" "${LLM:?set LLM}"; chmod +x "$PROBE" "$LLM"
MOD="${MODELS:-}"
if [ -z "$MOD" ]; then
  for d in "$HOME/ail-train-work/mac-gpu-check/models" "$HOME/ail-train-work/ace-synth/models" "$HOME/Documents/Projects/music/engine/models/gguf"; do
    if [ -e "$d/acestep-v15-turbo-Q8_0.gguf" ]; then MOD="$d"; break; fi
  done
fi
[ -n "$MOD" ] || { echo "acestep-v15-turbo-Q8_0.gguf not found (MODELS=DIR sets its directory)" >&2; exit 2; }
DIT="$MOD/acestep-v15-turbo-Q8_0.gguf"
out="$w/result.md"; : > "$out"; put() { echo "$*" | tee -a "$out"; }
put "# first use of the weights on the GPU, $(sysctl -n machdep.cpu.brand_string), macOS $(sw_vers -productVersion), $(($(sysctl -n hw.memsize) >> 30)) GB, $(date -u +%FT%RZ), load $(sysctl -n vm.loadavg)"
put "models $MOD, DiT $(($(stat -L -f %z "$DIT") / 1048576)) MB"
t() { python3 -c 'import time; print(time.time())'; }
put ""; put "## Probe (ms)"
a=$(t); cat "$DIT" > /dev/null; b=$(t); cat "$DIT" > /dev/null; c=$(t)
put "reading the file: $(python3 -c "print(f'{$b-$a:.2f} s, again {$c-$b:.2f} s')") (the same twice: it was in memory already, or does not stay there)"
put ""; put "| mode | size | make buffers | prepare | 1st read | 2nd | 3rd | after 0.5 s idle | after 2 s | after 5 s |"; put "|---|---|---|---|---|---|---|---|---|---|"
one() { cat "$1" > /dev/null; "$PROBE" "$@" 2>&1 | sed -e 's/| \(make\|prepare\|read\|after [0-9]* ms idle\) /| /g' -e 's/make //; s/prepare //; s/read //g; s/after [0-9]* ms idle //g' | tee -a "$out"; }
for m in none cpu ask bind touch keep lazy cputouch cpukeep; do one "$DIT" "$m" 264; done
for m in cpukeep cputouch lazy keep touch bind ask cpu none; do one "$DIT" "$m" 264; done
put "copy (needs the file's size in memory again), then fewer buffers, then a smaller file:"
one "$DIT" copy 264
one "$DIT" none 24; one "$DIT" keep 24
small=$(ls -S "$MOD"/*.gguf | grep -v acestep-v15 | head -1)
if [ -n "$small" ]; then put "$(basename "$small"):"; one "$small" none 264; one "$small" touch 264; one "$small" keep 264; fi

put ""; put "## 30 s Draft song, ace-synth --device MTL0"
put "| round | warm | whole s | text encoder load + run ms | DiT load ms | waited or keep ms | step 1 ms | steps 2-8 ms each | DiT total ms | VAE ms | footprint MB | swap pages | wav |"
put "|---|---|---|---|---|---|---|---|---|---|---|---|---|"
song() { # ROUND MODE
  mkdir -p "s-$2"; cat > "s-$2/request.json" <<'J'
{"caption": "A warm acoustic pop song with fingerpicked guitar, soft drums and a clear female voice", "lyrics": "[Verse]\nMorning light across the floor\nCoffee waiting by the door\n[Chorus]\nStay a little while with me\nLike the river finds the sea", "bpm": 96, "duration": 30, "keyscale": "G major", "timesignature": "4", "vocal_language": "en", "seed": 42, "inference_steps": 8, "guidance_scale": 1.0, "shift": 3.0, "synth_model": "acestep-v15-turbo-Q8_0.gguf"}
J
  rm -f "s-$2"/*.wav; local s0 s1; s0=$(vm_stat | awk '/Swapouts/{print int($2)}')
  AIL_ACE_GPU_WARM="$2" /usr/bin/time -l "$LLM" ace-synth --models "$MOD" --request "s-$2/request.json" --vae-chunk 256 --vae-overlap 32 --device MTL0 > "s-$2/log" 2>&1 || { put "$2 failed: $(tail -3 "s-$2/log")"; return; }
  s1=$(vm_stat | awk '/Swapouts/{print int($2)}')
  python3 - "$1" "$2" "$((s1 - s0))" <<'PY' | tee -a "$out"
import glob, hashlib, re, sys
r, m, sw = sys.argv[1:]; s = open(f"s-{m}/log").read()
g = lambda p: next(iter(re.findall(p, s)), "?")
st = [int(x) for x in re.findall(r"\[DiT\] Step .*?\((\d+) ms\)", s)] or [0]
h = hashlib.sha256(open(glob.glob(f"s-{m}/*.wav")[0], "rb").read()).hexdigest()[:8]
fp = g(r"(\d+)\s+peak memory footprint"); fp = int(fp) // 1048576 if fp != "?" else "?"
print("|", " | ".join(map(str, [r, m, g(r"([\d.]+) real"), g(r"Load TextEnc: (\d+)") + " + " + g(r"Encode-TextEnc\] (\d+)") + " + " + g(r"enc_S=\d+, (\d+)"), g(r"Load DiT: (\d+)"),
  "+".join(re.findall(r"after (\d+) ms more|kept on the GPU: (\d+) ms", s) and ["".join(x) for x in re.findall(r"after (\d+) ms more|kept on the GPU: (\d+) ms", s)]) or "-", st[0], f"{sum(st[1:]) / max(1, len(st) - 1):.0f}", g(r"DiT-Generate\] Total: (\d+)"), g(r"Decode: (\d+)"), fp, sw, h])), "|")
PY
}
song 0 off > /dev/null 2>&1; sed -i '' '/^| 0 | off/d' "$out"   # the kernels are compiled and cached once, not counted
for m in off touch early keep earlykeep twice; do song 1 "$m"; done
for m in twice earlykeep keep early touch off; do song 2 "$m"; done
for m in keep off earlykeep twice touch early; do song 3 "$m"; done
put ""; put "load at the end $(sysctl -n vm.loadavg); $(sysctl -n vm.swapusage)"
