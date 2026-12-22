#!/usr/bin/env bash
# Lane ace-dit, Mac job: Ail-LLM PR 594 against its base (main 420bceb8), in turn, 3 rounds. Songs on --device MTL0.
# Usage: OLD=/path/ail-llm-main NEW=/path/ail-llm-594 [MODELS=DIR] [ROUNDS=3] bash mac-dit.sh
#   both binaries built with AIL 9e15c9f5. MODELS holds the text encoder, VAE, turbo and (for the final rows) SFT files;
#   without the SFT file the final rows are left out. Copies nothing, deletes nothing.
# Book: --cpu 4 --mem 3000 --minutes 15 --gpu --quiet. Prints text; results stay in ~/ail-train-work/ace-dit/.
set -uo pipefail
: "${OLD:?OLD binary}" "${NEW:?NEW binary}"
W="$HOME/ail-train-work/ace-dit"; RES="$W/dit-$(date -u +%Y%m%dT%H%M%SZ)"; mkdir -p "$RES" || exit 1
if [ -z "${MODELS:-}" ]; then
  for d in "$HOME"/ail-train-work/*/models; do [ -f "$d/acestep-v15-turbo-Q8_0.gguf" ] && MODELS="$d" && break; done
fi
if [ -z "${MODELS:-}" ]; then
  e="$HOME/Documents/Projects/music/engine"; [ -d "$e" ] || e="/Volumes/MacApkDrive/MovedFromMac/Users/macintosh/Documents/Projects/music/engine"
  MODELS="$e/models/gguf"; echo "NOTE: models on $MODELS; loading is not timed fairly from a USB drive, the step times are"
fi
[ -f "$MODELS/acestep-v15-turbo-Q8_0.gguf" ] || { echo "no turbo model in $MODELS"; exit 1; }
req() { # file model steps guidance shift extra
  printf '{"synth_model":"%s","caption":"Upbeat indie pop with bright electric guitars, punchy drums and a female vocal","lyrics":"[verse]\\nWalking down the open road\\nSunlight on my face\\n[chorus]\\nWe are running free tonight","bpm":120,"keyscale":"G major","timesignature":"4","vocal_language":"en","duration":30,"inference_steps":%s,"guidance_scale":%s,"shift":%s,"seed":42,"output_format":"wav16"%s}\n' "$2" "$3" "$4" "$5" "${6:-}" >"$1"
}
T=acestep-v15-turbo-Q8_0.gguf; S=acestep-v15-sft-Q8_0.gguf
run() { # label binary request args...
  local lab="$1" bin="$2" rq="$3"; shift 3
  if pgrep -x Discord >/dev/null; then echo "Discord open, stopping"; exit 1; fi
  AIL_ACE_GPU_SPLIT=1 /usr/bin/time -l "$bin" ace-synth --models "$MODELS" --request "$rq" --vae-chunk 256 --vae-overlap 32 --device MTL0 "$@" >"$RES/$lab.log" 2>&1
  local rc=$?
  python3 - "$RES/$lab.log" "$lab" $rc "${rq%.json}"[0-9].wav <<'PY'
import sys, re, hashlib, statistics as st
t = open(sys.argv[1], errors='replace').read()
steps = [int(x) for x in re.findall(r'\[DiT\] Step \d+/\d+ t=\S+ \((\d+) ms\)', t)]
sp = re.findall(r'step split: before (\S+) ms, run_all (\S+) ms, after (\S+) ms', t)
f = lambda i: st.median(float(x[i]) for x in sp) if sp else float('nan')
real = re.search(r'([\d.]+) real', t); peak = re.search(r'(\d+)\s+peak memory footprint', t)
dit = re.findall(r'\[DiT-Generate\] Total: (\d+) ms', t); enc = re.findall(r'\[Encode-(?:Src|Timbre)\].*?, (\d+) ms', t)
sha = ' '.join(hashlib.sha256(open(w, 'rb').read()).hexdigest()[:12] for w in sys.argv[4:])
print(f"{sys.argv[2]:16s} rc {sys.argv[3]} | whole {real.group(1) if real else '?'} s | DiT {'+'.join(dit)} ms | step 1 {steps[0] if steps else '?'} ms, later (median) {st.median(steps[1:]) if len(steps) > 1 else '?'} ms | GPU split median {f(0):.1f} / {f(1):.1f} / {f(2):.1f} ms | VAE encode {'+'.join(enc) or '-'} ms | peak {int(peak.group(1)) / 1048576 if peak else 0:.0f} MB | wav {sha}")
PY
}
echo "# PR 594 against main, $(date -u), $(sysctl -n machdep.cpu.brand_string), models $MODELS"
echo "old $(shasum -a 256 "$OLD" | cut -c1-12), new $(shasum -a 256 "$NEW" | cut -c1-12)"
for v in old new; do
  mkdir -p "$RES/$v"
  req "$RES/$v/draft.json" $T 8 1.0 3.0
  req "$RES/$v/final.json" $S 10 7.0 1.0
  req "$RES/$v/blend.json" $T 8 1.0 3.0 ',"task_type":"cover-nofsq","cover_noise_strength":0.4,"audio_cover_strength":1.0'
  req "$RES/$v/two.json" $T 8 1.0 3.0 ',"synth_batch_size":2'
done
for r in $(seq "${ROUNDS:-3}"); do
  for v in old new; do
    b="$OLD"; [ $v = new ] && b="$NEW"
    run "draft-$v-$r" "$b" "$RES/$v/draft.json"
    [ -f "$RES/src.wav" ] || cp "$RES/$v/draft0.wav" "$RES/src.wav"
    [ -f "$MODELS/$S" ] && run "final10-$v-$r" "$b" "$RES/$v/final.json"
    run "blend-$v-$r" "$b" "$RES/$v/blend.json" --src-audio "$RES/src.wav" --ref-audio "$RES/src.wav"
    [ "$r" = 1 ] && run "two-$v-$r" "$b" "$RES/$v/two.json"
  done
done
python3 - "$RES" <<'PY'
import sys, struct, math, array
def rd(p):
    b = open(p, 'rb').read(); a = array.array('h'); a.frombytes(b[44:44 + (len(b) - 44) // 2 * 2]); return a
for n in ('draft0', 'final0', 'blend0', 'two0', 'two1'):
    try:
        a, b = rd(f'{sys.argv[1]}/new/{n}.wav'), rd(f'{sys.argv[1]}/old/{n}.wav')
        e = sum((x - y) ** 2 for x, y in zip(a, b)); s = sum(y * y for y in b)
        print(f'{n}: new against old {"same bytes" if e == 0 else "%.1f dB" % (10 * math.log10(s / e))}')
    except Exception as x: print(n, 'not compared:', x)
PY
echo "done $(date -u); logs in $RES"
