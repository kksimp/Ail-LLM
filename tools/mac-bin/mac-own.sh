#!/usr/bin/env bash
# Lane ace-dit, Mac job 3: the song model's Q8_0 products without threadgroup memory ("own"), against today's kernel. One binary,
# the kernel chosen by environment; the turbo model, a 30 s song, 8 steps, --device MTL0.
# Usage: BIN=/path/ail-llm [MODELS=DIR] bash mac-own.sh
# Book: --cpu 4 --mem 4500 --minutes 15 --gpu --quiet (the "packed" rows hold a second copy of the weights, about 1.4 GB more).
# Copies nothing, deletes nothing; results stay in ~/ail-train-work/ace-dit/. Stops when Discord opens or free disk is under 10 GB.
set -uo pipefail
: "${BIN:?BIN}"
W="$HOME/ail-train-work/ace-dit"; RES="$W/own-$(date -u +%Y%m%dT%H%M%SZ)"; mkdir -p "$RES" || exit 1
if [ -z "${MODELS:-}" ]; then
  for d in "$HOME"/ail-train-work/*/models; do [ -f "$d/acestep-v15-turbo-Q8_0.gguf" ] && MODELS="$d" && break; done
fi
[ -f "${MODELS:-}/acestep-v15-turbo-Q8_0.gguf" ] || { echo "no turbo model; set MODELS"; exit 1; }
run() { # label [VAR=value...]
  local lab="$1"; shift
  if pgrep -x Discord >/dev/null; then echo "Discord open, stopping"; exit 1; fi
  [ "$(df -g "$HOME" | awk 'NR==2{print $4}')" -ge 10 ] || { echo "under 10 GB free, stopping"; exit 1; }
  mkdir -p "$RES/$lab"
  printf '{"synth_model":"acestep-v15-turbo-Q8_0.gguf","caption":"Upbeat indie pop with bright electric guitars, punchy drums and a female vocal","lyrics":"[verse]\\nWalking down the open road\\nSunlight on my face\\n[chorus]\\nWe are running free tonight","bpm":120,"keyscale":"G major","timesignature":"4","vocal_language":"en","duration":30,"inference_steps":8,"guidance_scale":1.0,"shift":3.0,"seed":42,"output_format":"wav16"}\n' >"$RES/$lab/s.json"
  env AIL_ACE_GPU_SPLIT=1 "$@" /usr/bin/time -l "$BIN" ace-synth --models "$MODELS" --request "$RES/$lab/s.json" --vae-chunk 256 --vae-overlap 32 --device MTL0 >"$RES/$lab/log" 2>&1
  local rc=$?
  python3 - "$RES" "$lab" $rc <<'PY'
import sys, re, math, array, statistics as st
res, lab, rc = sys.argv[1:4]
t = open(f'{res}/{lab}/log', errors='replace').read()
sp = [float(x) for x in re.findall(r'step split: before \S+ ms, run_all (\S+) ms', t)]
real = re.search(r'([\d.]+) real', t); peak = re.search(r'(\d+)\s+peak memory footprint', t); rss = re.search(r'(\d+)\s+maximum resident', t)
def rd(l):
    b = open(f'{res}/{l}/s0.wav', 'rb').read()[44:]; a = array.array('h'); a.frombytes(b[:len(b) // 2 * 2]); return a
try:
    a, b = rd(lab), rd('base1'); e = sum((x - y) ** 2 for x, y in zip(a, b)); s = sum(y * y for y in b)
    snr = 'same bytes' if e == 0 else '%.1f dB' % (10 * math.log10(s / e))
except Exception as x: snr = f'no WAV ({x})'
mb = lambda m: f'{int(m.group(1)) / 1048576:.0f}' if m else '?'
f = lambda x: f'{x:.1f}' if x is not None else '?'
print(f"| {lab} | {f(st.median(sp[1:]) if len(sp) > 1 else None)} | {f(min(sp[1:]) if len(sp) > 1 else None)} | {f(sp[0] if sp else None)} | {real.group(1) if real else '?'} | {mb(peak)} | {mb(rss)} | {snr} | {'' if rc == '0' else 'exit ' + rc} |")
for l in t.splitlines():
    if re.search(r'unavailable|error|fail', l, re.I): print('  ', l[:400])
PY
}
echo "# own products, $(date -u), $(sysctl -n machdep.cpu.brand_string), load $(sysctl -n vm.loadavg), binary $(shasum -a 256 "$BIN" | cut -c1-12), models $MODELS"
echo "| kernel | GPU ms a step (median, steps 2-8) | least | step 1 | whole s | peak MB | RSS MB | WAV against base1 | |"
echo "|---|---|---|---|---|---|---|---|---|"
G=AIL_ACE_GPU_GEMM
run base1
# what a step costs without its products, and without its attention too
run base-no-products AIL_ACE_GPU_SKIP=mm
run base-no-products-no-attention AIL_ACE_GPU_SKIP="mm attn"
run own44 $G="own 4 4"
run own44-nojoin $G="own 4 4" AIL_ACE_GPU_JOIN=none
run own44-glu $G="own 4 4" AIL_ACE_GPU_JOIN=glu
run own64 $G="own 6 4"
run own46 $G="own 4 6"
run own66 $G="own 6 6"
run own84 $G="own 8 4"
run own44hf $G="own 4 4 hf"
run own66hf $G="own 6 6 hf"
run packed44 $G="own 4 4 packed"
run packed44-nojoin $G="own 4 4 packed" AIL_ACE_GPU_JOIN=none
run packed66 $G="own 6 6 packed"
run packed44hf $G="own 4 4 packed hf"
run packed66hf $G="own 6 6 packed hf"
run base2
echo "done $(date -u), load $(sysctl -n vm.loadavg); logs in $RES"
