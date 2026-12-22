#!/usr/bin/env bash
# Mac job: does reading the models' files ahead while the text encoder runs make a song faster? Lane moe-cpu.
# Whole 30 s Draft songs with ail-llm's AIL_ACE_GPU_WARM: off (as main), touch (a GPU job over the DiT's pages before step 1),
# ask (madvise first), ahead (a task reads the files first; the new default). 5 rounds in changing order.
# Nothing is built or downloaded; text results only.
#   LLM=<ail-llm binary> bash mac-read-ahead.sh
# Booking: 4 cores, 6000 MB, 15 minutes, GPU YES, quiet YES.  Result: ~/ail-train-work/read-ahead/result.md (also printed).
set -uo pipefail
w="$HOME/ail-train-work/read-ahead"; mkdir -p "$w"; cd "$w"
: "${LLM:?set LLM}"; chmod +x "$LLM"
MOD="${MODELS:-}"
if [ -z "$MOD" ]; then
  for d in "$HOME/ail-train-work/mac-gpu-check/models" "$HOME/ail-train-work/ace-synth/models" "$HOME/Documents/Projects/music/engine/models/gguf"; do
    if [ -e "$d/acestep-v15-turbo-Q8_0.gguf" ]; then MOD="$d"; break; fi
  done
fi
[ -n "$MOD" ] || { echo "acestep-v15-turbo-Q8_0.gguf not found (MODELS=DIR sets its directory)" >&2; exit 2; }
DIT="$MOD/acestep-v15-turbo-Q8_0.gguf"
out="$w/result.md"; : > "$out"; put() { echo "$*" | tee -a "$out"; }
put "# reading the weights ahead, $(sysctl -n machdep.cpu.brand_string), macOS $(sw_vers -productVersion), $(($(sysctl -n hw.memsize) >> 30)) GB, $(date -u +%FT%RZ), load $(sysctl -n vm.loadavg)"
put "models $MOD, DiT $(($(stat -L -f %z "$DIT") / 1048576)) MB"
t() { python3 -c 'import time; print(time.time())'; }
put ""; put "## 30 s Draft song, ace-synth --device MTL0"
put "| round | warm | whole s | text encoder load + run ms | DiT load ms | read ahead ms, waited ms, GPU job ms | step 1 ms | steps 2-8 ms each | DiT total ms | VAE ms | footprint MB | swap pages | wav | DiT file in memory before, after % |"
put "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
inmem() { python3 - "$DIT" <<'PY' 2>/dev/null || echo "?"
import ctypes, mmap, os, sys
fd = os.open(sys.argv[1], os.O_RDONLY); n = os.fstat(fd).st_size; pg = mmap.PAGESIZE
c = ctypes.CDLL(None, use_errno=True)
c.mmap.restype = ctypes.c_void_p; c.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
c.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
p = c.mmap(None, n, 1, 1, fd, 0); k = (n + pg - 1) // pg; v = ctypes.create_string_buffer(k)
assert c.mincore(p, n, v) == 0
print(round(100 * sum(b & 1 for b in v.raw[:k]) / k))
PY
}
song() { # ROUND MODE
  mkdir -p "s-$2"; cat > "s-$2/request.json" <<'J'
{"caption": "A warm acoustic pop song with fingerpicked guitar, soft drums and a clear female voice", "lyrics": "[Verse]\nMorning light across the floor\nCoffee waiting by the door\n[Chorus]\nStay a little while with me\nLike the river finds the sea", "bpm": 96, "duration": 30, "keyscale": "G major", "timesignature": "4", "vocal_language": "en", "seed": 42, "output_format": "wav16", "inference_steps": 8, "guidance_scale": 1.0, "shift": 3.0, "synth_model": "acestep-v15-turbo-Q8_0.gguf"}
J
  local s0 s1; s0=$(vm_stat | awk '/Swapouts/{print int($2)}')
  local m0 m1; m0=$(inmem)
  AIL_ACE_GPU_WARM="$2" /usr/bin/time -l "$LLM" ace-synth --models "$MOD" --request "s-$2/request.json" --vae-chunk 256 --vae-overlap 32 --device MTL0 > "s-$2/log" 2>&1 || { put "$2 failed: $(tail -3 "s-$2/log")"; return; }
  m1=$(inmem); s1=$(vm_stat | awk '/Swapouts/{print int($2)}')
  python3 - "$1" "$2" "$((s1 - s0))" "$m0, $m1" <<'PY' | tee -a "$out"
import glob, hashlib, re, sys
r, m, sw, im = sys.argv[1:]; s = open(f"s-{m}/log").read()
g = lambda p: next(iter(re.findall(p, s)), "?")
st = [int(x) for x in re.findall(r"\[DiT\] Step .*?\((\d+) ms\)", s)] or [0]
h = hashlib.sha256(open(glob.glob(f"s-{m}/*.wav")[0], "rb").read()).hexdigest()[:8]
fp = g(r"(\d+)\s+peak memory footprint"); fp = int(fp) // 1048576 if fp != "?" else "?"
print("|", " | ".join(map(str, [r, m, g(r"([\d.]+) real"), g(r"Load TextEnc: (\d+)") + " + " + g(r"Encode-TextEnc\] (\d+)") + " + " + g(r"enc_S=\d+, (\d+)"), g(r"Load DiT: (\d+)"),
  g(r"Read ahead: (\d+)") + ", " + g(r"Read ahead: \d+ ms, (\d+)") + ", " + g(r"weights on the GPU: (\d+)"), st[0], f"{sum(st[1:]) / max(1, len(st) - 1):.0f}", g(r"DiT-Generate\] Total: (\d+)"), g(r"Decode: (\d+)"), fp, sw, h, im])), "|")
PY
}
song 0 off > /dev/null 2>&1; sed -i '' '/^| 0 | off/d' "$out"   # the kernels are compiled and cached once, not counted
for m in off ahead ask touch; do song 1 "$m"; done
for m in touch ask ahead off; do song 2 "$m"; done
for m in ahead off touch ask; do song 3 "$m"; done
for m in ask touch off ahead; do song 4 "$m"; done
for m in ahead ask off touch; do song 5 "$m"; done
python3 - "$out" <<'PY' | tee -a "$out"
import sys
from statistics import median
rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in open(sys.argv[1]) if l.startswith("| ") and l[2].isdigit()]
print("\nmedians, whole song s: " + ", ".join(f"{m} {median(float(r[2]) for r in rows if r[1] == m):.2f}" for m in ("off", "touch", "ask", "ahead")))
PY
put ""; put "load at the end $(sysctl -n vm.loadavg); $(sysctl -n vm.swapusage)"
