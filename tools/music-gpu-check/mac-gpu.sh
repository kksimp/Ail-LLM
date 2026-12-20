#!/usr/bin/env bash
# Lane mac-gpu-check, one Mac job: every music model's GPU path in ail-llm against the engine's own
# GPU runner on the M2, same inputs, two runs each on a quiet Mac. Prints text only.
#   ace-synth (whole song, 30 s and 3 min turbo, 30 s SFT Final): ail-llm `--device MTL0`
#       vs the engine's acestep.cpp ace-synth (Metal)
#   VAE decode (10 s and 3 min): ail-llm `ace vae decode --gpu` vs acestep.cpp neural-codec (Metal)
#   FLUX (1024x1024 and 256x256, 4 steps): ail-llm `flux --gpu` vs mflux (engine .venv-img)
#   Whisper (speech + a 90 s song): ail-llm `whisper --neural` (Core ML) vs mlx-whisper
# Rules built in: waits for no mac-gate and load < 3 before every timed run; models on the internal
# disk (links to copies other jobs already made, else one copy, only while 14 GB would stay free);
# stops if free disk drops under 10 GB; a watchdog kills any run whose process tree goes over 12 GB
# resident or runs past its time limit.
# Usage: bash mac-gpu.sh [BRANCH]   (default: the lane branch; main once it merges)
#   PARTS="synth vae flux whisper" to pick parts; SYNTH_CASES="t30 t180 s30".
set -uo pipefail
BRANCH="${1:-${BRANCH:-claude/project-thread-yafo5g}}"   # Ail-LLM PR 498: whole DiT step on the GPU, AIL pinned to PR 2851
PARTS="${PARTS:-synth vae flux whisper}"
SYNTH_CASES="${SYNTH_CASES:-t30 t180 s30}"
music="$HOME/Documents/Projects/music"
[ -d "$music/engine" ] || music="/Volumes/MacApkDrive/MovedFromMac/Users/macintosh/Documents/Projects/music"
ENGINE="$music/engine"
W="$HOME/ail-train-work/mac-gpu-check"; mkdir -p "$W"; cd "$W"
STAMP="$(date -u +%Y%m%dT%H%MZ)"
RES="$W/results-$STAMP"; mkdir -p "$RES"
OUT="$RES/result.md"
put() { echo "$*" | tee -a "$OUT"; }
log() { echo "[$(date -u +%H:%M:%S)] $*" >&2; }

# ---- guards ----
free_gb() { df -g "$HOME" | awk 'NR==2{print $4}'; }
quiet() {
  local waited=0
  while pgrep -f mac-gate >/dev/null 2>&1 || [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -ge 3 ]; do
    [ $((waited % 600)) -eq 0 ] && log "waiting for a quiet Mac (load $(sysctl -n vm.loadavg))"
    sleep 30; waited=$((waited + 30))
  done
  if [ "$(free_gb)" -lt 10 ]; then put "STOP: under 10 GB free disk ($(free_gb) GB)"; exit 1; fi
}
tree_rss_kb() { # total RSS (KB) of pid and its descendants
  local pids="$1" all="$1" next
  while [ -n "$pids" ]; do
    next="$(for p in $pids; do pgrep -P "$p"; done | tr '\n' ' ')"
    all="$all $next"; pids="$(echo $next)"
  done
  ps -o rss= -p "$(echo $all | tr ' ' ',')" 2>/dev/null | awk '{s+=$1} END{print s+0}'
}
# timed LABEL LIMIT_S LOG cmd...: runs under /usr/bin/time -l with the watchdog; prints one line.
timed() {
  local label="$1" limit="$2" lf="$3"; shift 3
  quiet
  local t0; t0=$(python3 -c 'import time; print(time.time())')
  /usr/bin/time -l "$@" >"$lf" 2>&1 &
  local pid=$! peak=0 r killed=""
  while kill -0 "$pid" 2>/dev/null; do
    sleep 3
    r=$(tree_rss_kb "$pid"); [ "$r" -gt "$peak" ] && peak=$r
    if [ "$r" -gt $((12 * 1024 * 1024)) ]; then killed="over 12 GB"; fi
    if [ $(( $(date +%s) - ${t0%.*} )) -gt "$limit" ]; then killed="past ${limit} s"; fi
    if [ -n "$killed" ]; then pkill -9 -P "$pid" 2>/dev/null; kill -9 "$pid" 2>/dev/null; break; fi
  done
  wait "$pid" 2>/dev/null; local rc=$?
  local wall; wall=$(python3 -c "import time; print(f'{time.time() - $t0:.1f}')")
  local mx fp
  mx=$(awk '/maximum resident/{print int($1/1048576)}' "$lf" | tail -1)
  fp=$(awk '/peak memory footprint/{print int($1/1048576)}' "$lf" | tail -1)
  if [ -n "$killed" ]; then put "- $label: KILLED ($killed), watchdog peak $((peak / 1024)) MB"
  else put "- $label: ${wall} s wall, max RSS ${mx:-?} MB, peak footprint ${fp:-?} MB$([ "$rc" -ne 0 ] && echo " (exit $rc)")"; fi
}

# A python with numpy (engine venvs have it).
PY=python3
for p in "$ENGINE/.venv-llm/bin/python" "$ENGINE/.venv-img/bin/python" "$ENGINE/.venv-vc/bin/python" python3; do
  if [ -x "$p" ] || command -v "$p" >/dev/null; then "$p" -c 'import numpy' 2>/dev/null && { PY="$p"; break; }; fi
done
snr() { # ours ref label  (WAV 16/32-bit or raw f32)
  "$PY" - "$@" <<'EOF' | tee -a "$OUT"
import sys, struct, numpy as np
def rd(p):
    b = open(p, 'rb').read()
    if b[:4] == b'RIFF':
        fmt = struct.unpack('<H', b[20:22])[0]; i = b.find(b'data') + 8
        return np.frombuffer(b[i:], '<f4' if fmt == 3 else '<i2').astype(np.float64) / (1 if fmt == 3 else 32768)
    return np.frombuffer(b, '<f4').astype(np.float64)
try:
    a, r = rd(sys.argv[1]), rd(sys.argv[2]); n = min(len(a), len(r)); d = a[:n] - r[:n]
    print('  %s: SNR %.1f dB, max abs %.3g (%d vs %d samples)' % (sys.argv[3], 10 * np.log10((r[:n] ** 2).sum() / max((d ** 2).sum(), 1e-30)), abs(d).max(), len(a), len(r)))
except Exception as e:
    print('  %s: no SNR (%s)' % (sys.argv[3], e))
EOF
}

# ---- ail-llm ----
if [ ! -d Ail-LLM/.git ]; then git clone -q https://github.com/kksimp/Ail-LLM; fi
git -C Ail-LLM fetch -q origin "$BRANCH" && git -C Ail-LLM checkout -q -B lane FETCH_HEAD
log "building ail-llm $(git -C Ail-LLM rev-parse --short HEAD)"
(cd Ail-LLM && ./run.sh build) >"$RES/build.log" 2>&1 || { tail -20 "$RES/build.log"; echo "ail-llm build failed"; exit 1; }
LLM="$W/Ail-LLM/build/ail-llm"

put "# mac-gpu-check, $(hostname -s), $(date -u)"
put "$(sysctl -n machdep.cpu.brand_string), $(($(sysctl -n hw.memsize) / 1073741824)) GB, macOS $(sw_vers -productVersion); ail-llm $BRANCH @ $(git -C Ail-LLM rev-parse --short HEAD) (AIL $(cut -c1-9 Ail-LLM/.ail-version)); acestep.cpp $(git -C "$ENGINE/acestep.cpp" rev-parse --short HEAD 2>/dev/null || echo '?'); free disk $(free_gb) GB"

# ---- models on the internal disk (links to existing internal copies when possible) ----
MOD="$W/models"; mkdir -p "$MOD"
for f in Qwen3-Embedding-0.6B-Q8_0.gguf vae-BF16.gguf acestep-v15-turbo-Q8_0.gguf acestep-v15-sft-Q8_0.gguf; do
  [ -e "$MOD/$f" ] && continue
  for d in "$HOME/ail-train-work/ace-synth/models" "$HOME/ail-train-work/ace-dit/models" "$HOME/ail-train-work/ace-vae/models"; do
    if [ -f "$d/$f" ]; then ln -s "$d/$f" "$MOD/$f"; break; fi
  done
  [ -e "$MOD/$f" ] && continue
  if [ "$(free_gb)" -lt 14 ]; then put "only $(free_gb) GB free: not copying $f"; continue; fi
  log "copying $f to the internal disk"; cp "$ENGINE/models/gguf/$f" "$MOD/$f"
done

# ================= 1. ace-synth: whole songs =================
if [[ " $PARTS " == *" synth "* ]]; then
  SYNTH="$(find "$ENGINE/acestep.cpp" -type f -name ace-synth -perm -u+x 2>/dev/null | head -1)"
  CODEC="$(find "$ENGINE/acestep.cpp" -type f -name neural-codec -perm -u+x 2>/dev/null | head -1)"
  put ""; put "## ace-synth, whole song (ail-llm --device MTL0 vs acestep.cpp Metal, --vae-chunk 256 --vae-overlap 32)"
  if [ -z "$SYNTH" ]; then put "no ace-synth under $ENGINE/acestep.cpp"; else
    PLAN="$(ls -t "$ENGINE"/outputs/*.plan.json "$music"/outputs/*.plan.json 2>/dev/null | head -1 || true)"
    if [ -n "$PLAN" ]; then put "request: audio codes from $(basename "$PLAN"), seed 42"; else put "request: text only, seed 42"; fi
    python3 - "$RES" "${PLAN:-}" <<'EOF'
import json, os, sys
res, plan = sys.argv[1], sys.argv[2]
p = json.load(open(plan)) if plan else {}
codes = [c for c in str(p.get("audio_codes", "")).split(",") if c.strip()]
base = {"caption": p.get("caption") or "Upbeat indie pop with bright electric guitars, punchy drums and a catchy female vocal",
        "lyrics": p.get("lyrics") or "[verse]\nWalking down the open road\nSunlight on my face\n[chorus]\nWe are running free tonight\nNothing in our way",
        "bpm": p.get("bpm") or 120, "keyscale": p.get("keyscale") or "G major", "timesignature": p.get("timesignature") or "4",
        "vocal_language": p.get("vocal_language") or "en", "seed": 42, "output_format": "wav16"}
cases = {"t30": ("turbo", 30, 8, 1.0, 3.0), "t180": ("turbo", 180, 8, 1.0, 3.0), "s30": ("sft", 30, 50, 7.0, 1.0)}
for name, (m, secs, steps, g, shift) in cases.items():
    r = dict(base, synth_model=f"acestep-v15-{m}-Q8_0.gguf", duration=secs, inference_steps=steps, guidance_scale=g, shift=shift)
    if codes:
        r["audio_codes"] = ",".join(codes[:secs * 5]); r["duration"] = min(secs, len(codes) / 5)
    for who in ("ace", "gpu"):
        os.makedirs(f"{res}/{name}-{who}", exist_ok=True)
        json.dump(r, open(f"{res}/{name}-{who}/request.json", "w"), indent=1)
EOF
    stages() { grep -E 'DiT-Generate\] Total|DiT\] Step 1/|VAE-Decode Batch0\] Decode|whole step|FATAL|Fail|failed' "$1" | sed 's/^ */    /' | tr '\n' ' '; }
    for c in $SYNTH_CASES; do
      put "### $c"
      for run in 1 2; do
        rm -f "$RES/$c-ace/request0.wav"
        timed "$c acestep.cpp Metal run $run" 3600 "$RES/$c-ace-$run.log" \
          "$SYNTH" --models "$MOD" --request "$RES/$c-ace/request.json" --vae-chunk 256 --vae-overlap 32
        put "    $(stages "$RES/$c-ace-$run.log")"
        timed "$c ail-llm MTL0 run $run" 3600 "$RES/$c-gpu-$run.log" \
          "$LLM" ace-synth --models "$MOD" --request "$RES/$c-gpu/request.json" --vae-chunk 256 --vae-overlap 32 --device MTL0
        put "    $(stages "$RES/$c-gpu-$run.log")"
      done
      snr "$RES/$c-gpu/request0.wav" "$RES/$c-ace/request0.wav" "$c ail-llm MTL0 vs acestep.cpp Metal (wav16)"
      if [ "$c" = t30 ]; then
        # the plain attention kernel in place of the flash one: same song, a check of the flash path
        cp "$RES/$c-gpu/request0.wav" "$RES/$c-flash.wav" 2>/dev/null
        timed "$c ail-llm MTL0, plain attention (AIL_GPU_FLASH_MX=0)" 3600 "$RES/$c-plain.log" \
          env AIL_GPU_FLASH_MX=0 "$LLM" ace-synth --models "$MOD" --request "$RES/$c-gpu/request.json" --vae-chunk 256 --vae-overlap 32 --device MTL0
        put "    $(stages "$RES/$c-plain.log")"
        snr "$RES/$c-gpu/request0.wav" "$RES/$c-flash.wav" "$c plain vs flash attention"
      fi
    done
    rm -f "$RES"/*/request0.wav
  fi
fi

# ================= 2. VAE decode =================
if [[ " $PARTS " == *" vae "* ]]; then
  CODEC="$(find "$ENGINE/acestep.cpp" -type f -name neural-codec -perm -u+x 2>/dev/null | head -1)"
  VAE="$MOD/vae-BF16.gguf"
  put ""; put "## VAE decode (ail-llm ace vae decode --gpu vs acestep.cpp neural-codec Metal, chunk 256 overlap 32, wav32)"
  if [ -z "$CODEC" ] || [ ! -e "$VAE" ]; then put "no neural-codec or VAE file"; else
    for c in 10 180; do
      "$PY" - "$c" "$RES/s$c.wav" <<'EOF'
import numpy as np, sys, wave
sec = float(sys.argv[1]); sr = 48000; n = int(sec * sr); t = np.arange(n) / sr
rng = np.random.default_rng(0); x = np.zeros((2, n)); notes = [220, 277.18, 329.63, 440, 392, 349.23, 293.66, 261.63]
for i in range(int(sec * 2)):
    f = notes[i % 8]; s = int(i * sr / 2); e = min(n, s + sr // 2); tt = t[s:e] - t[s]; env = np.exp(-3 * tt)
    for h in range(1, 6):
        x[0, s:e] += 0.15 / h * env * np.sin(2 * np.pi * f * h * tt); x[1, s:e] += 0.15 / h * env * np.sin(2 * np.pi * f * h * 1.003 * tt + 0.3)
    if i % 2 == 0:
        b = min(e, s + 4000); x[:, s:b] += 0.3 * rng.standard_normal((2, b - s)) * np.exp(-np.arange(b - s) / 600)
w = wave.open(sys.argv[2], 'wb'); w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr)
w.writeframes((np.clip(x, -1, 1).T * 32767).astype('<i2').tobytes()); w.close()
EOF
      "$CODEC" --vae "$VAE" --encode -i "$RES/s$c.wav" -o "$RES/s$c.vae" --vae-chunk 256 --vae-overlap 32 >"$RES/enc-$c.log" 2>&1 \
        || { put "encode failed: $(tail -2 "$RES/enc-$c.log")"; continue; }
      put "### $c s of latents"
      for run in 1 2; do
        timed "$c s acestep.cpp Metal run $run" 1800 "$RES/vdec-ace-$c-$run.log" \
          "$CODEC" --vae "$VAE" --decode -i "$RES/s$c.vae" -o "$RES/s$c-ace.wav" --format wav32 --vae-chunk 256 --vae-overlap 32
        timed "$c s ail-llm --gpu run $run" 1800 "$RES/vdec-gpu-$c-$run.log" \
          "$LLM" ace vae decode "$VAE" "$RES/s$c.vae" "$RES/s$c-gpu.wav" --format wav32 --chunk 256 --overlap 32 --gpu
        put "    ail-llm: $(grep -iE 'gpu |weights up|ms|fail' "$RES/vdec-gpu-$c-$run.log" | grep -v 'resident\|page\|context\|signals\|messages\|block\|swaps\|instructions\|cycles\|footprint' | tr '\n' ' ' | cut -c1-300)"
      done
      snr "$RES/s$c-gpu.wav" "$RES/s$c-ace.wav" "$c s ail-llm --gpu vs acestep.cpp Metal"
      rm -f "$RES/s$c.wav" "$RES/s$c-ace.wav" "$RES/s$c-gpu.wav"
    done
  fi
fi

# ================= 3. FLUX =================
if [[ " $PARTS " == *" flux "* ]]; then
  ipy="$ENGINE/.venv-img/bin/python"; gen="$ENGINE/.venv-img/bin/mflux-generate-flux2"
  src="$ENGINE/models/image/flux2-klein-4b-q4"
  put ""; put "## FLUX (ail-llm flux --gpu vs mflux, 4 steps, guidance 1.0, seed 7, --low-ram as the engine runs it)"
  if [ ! -x "$gen" ] || [ ! -d "$src" ]; then put "no mflux or model in the engine"; else
    fm="$HOME/ail-train-work/music-flux/model"
    if [ ! -d "$fm/transformer" ]; then
      need=$(du -sk "$src" | awk '{print $1}'); fre=$(df -k "$HOME" | awk 'NR==2 {print $4}')
      if [ $((fre - need)) -gt $((15 * 1024 * 1024)) ]; then mkdir -p "$(dirname "$fm")"; cp -R "$src" "$fm.tmp" && mv "$fm.tmp" "$fm"
      else put "(not enough disk to copy the model: running from the engine folder)"; fm="$src"; fi
    fi
    put "mflux $("$ipy" -c 'import importlib.metadata as m; print(m.version("mflux"))'), mlx $("$ipy" -c 'import importlib.metadata as m; print(m.version("mlx"))')"
    prompt="a red fox sitting in snow, album cover"
    for size in 1024 256; do
      put "### ${size}x${size}"
      for run in 1 2; do
        timed "$size mflux run $run" 2400 "$RES/flux-m-$size-$run.log" \
          "$gen" --model "$fm" --base-model flux2-klein-4b --prompt "$prompt" --steps 4 --guidance 1.0 --width $size --height $size --seed 7 --low-ram --output "$RES/mflux$size.png"
        timed "$size ail-llm --gpu run $run" 2400 "$RES/flux-g-$size-$run.log" \
          "$LLM" flux "$fm" "$prompt" --seed 7 --size $size -o "$RES/ailg$size.png" --verbose --gpu
        put "    ail-llm: $(grep -vE 'resident|page|context|signals|messages|block|swaps|instructions|cycles|footprint|real|faults|involuntary|voluntary' "$RES/flux-g-$size-$run.log" | tail -6 | tr '\n' ' ' | cut -c1-400)"
      done
      "$ipy" -c "
import sys, numpy as np; from PIL import Image
a=np.asarray(Image.open(sys.argv[1]).convert('RGB')).astype(np.float64); m=np.asarray(Image.open(sys.argv[2]).convert('RGB')).astype(np.float64)
print('  $size ail-llm --gpu vs mflux picture: 8-bit PSNR %.1f dB' % (10*np.log10(255**2/max(((a-m)**2).mean(), 1e-9))))" "$RES/ailg$size.png" "$RES/mflux$size.png" 2>&1 | tail -1 | tee -a "$OUT"
    done
  fi
fi

# ================= 4. Whisper =================
if [[ " $PARTS " == *" whisper "* ]]; then
  wpy="$ENGINE/.venv-llm/bin/python"
  put ""; put "## Whisper (ail-llm --neural Core ML encoder vs mlx-whisper; language en, word times, hallucination silence 2.0)"
  src=""
  for d in "$ENGINE/models"/*whisper* "$ENGINE/models"/*/*whisper* "$HOME/.cache/huggingface/hub"/models--mlx-community--whisper-large-v3-turbo/snapshots/*; do
    if [ -f "$d/weights.safetensors" ] && [ -f "$d/config.json" ]; then src="$d"; break; fi
  done
  if [ ! -x "$wpy" ] || [ -z "$src" ]; then put "no .venv-llm or MLX whisper model"; else
    m="$HOME/ail-train-work/whisper-mac/model"; mkdir -p "$m"
    for f in config.json weights.safetensors; do
      [ -s "$m/$f" ] && [ "$(stat -f %z "$m/$f")" = "$(stat -Lf %z "$src/$f")" ] || cp -L "$src/$f" "$m/$f"
    done
    tik="$("$wpy" -c 'import mlx_whisper, os; print(os.path.join(os.path.dirname(mlx_whisper.__file__), "assets", "multilingual.tiktoken"))')"
    a="$RES/audio"; mkdir -p "$a"
    /usr/bin/say -o "$a/speech.aiff" "Ask not what your country can do for you. The lookout signalled the three master from Smyrna, Trieste and Naples. Go tell it on the mountain, over the hills and everywhere. Twelve drummers drumming, eleven pipers piping, ten lords a leaping."
    afconvert -f WAVE -d LEI16@16000 -c 1 "$a/speech.aiff" "$a/speech.wav"
    clips="speech"
    song="$(find "$ENGINE/outputs" "$music/outputs" -name '*.wav' -size +2M 2>/dev/null | head -1)"
    if [ -n "$song" ]; then
      afconvert -f WAVE -d LEI16@16000 -c 1 "$song" "$a/full.wav" && "$wpy" - "$a/full.wav" "$a/song.wav" <<'EOF' && clips="speech song"
import sys, wave
r = wave.open(sys.argv[1]); o = wave.open(sys.argv[2], "wb"); o.setparams(r.getparams())
o.writeframes(r.readframes(min(r.getnframes(), 90 * r.getframerate()))); o.close()
EOF
    fi
    cat > "$RES/mlxw.py" <<'EOF'
import json, sys, time
import mlx_whisper
t = time.time()
r = mlx_whisper.transcribe(sys.argv[2], path_or_hf_repo=sys.argv[1], language="en", word_timestamps=True,
                           no_speech_threshold=None, hallucination_silence_threshold=2.0)
json.dump({"text": r["text"], "segments": [{"start": s["start"], "end": s["end"], "text": s["text"],
           "words": [[x["word"], x["start"], x["end"], x["probability"]] for x in s.get("words", [])]} for s in r["segments"]]}, open(sys.argv[3], "w"))
print(f"transcribe {time.time() - t:.2f} s")
EOF
    cat > "$RES/cmp.py" <<'EOF'
import json, sys, difflib
a = json.load(open(sys.argv[1])); b = json.load(open(sys.argv[2]))
def words(d): return [(w[0].strip(), w[1], w[2]) for s in d["segments"] for w in s["words"]]
wa, wb = words(a), words(b)
sm = difflib.SequenceMatcher(a=[w[0] for w in wa], b=[w[0] for w in wb], autojunk=False)
same = sum(x.size for x in sm.get_matching_blocks())
d = [max(abs(wa[x.a + k][1] - wb[x.b + k][1]), abs(wa[x.a + k][2] - wb[x.b + k][2])) for x in sm.get_matching_blocks() for k in range(x.size)]
print(f"  {sys.argv[3]}: words {len(wa)} vs {len(wb)}, same {same}; times within 20 ms {sum(1 for v in d if v <= 0.0201)}/{len(d)}, max diff {max(d) if d else 0:.2f} s")
EOF
    # The first --neural run writes and compiles the Core ML encoder: timed apart.
    timed "Core ML encoder build (first --neural run)" 3600 "$RES/wh-build.log" \
      "$LLM" whisper "$m" "$a/speech.wav" --vocab "$tik" --words --json --hallucination-silence 2.0 --neural
    for f in $clips; do
      put "### $f ($("$wpy" -c "import wave,sys; r=wave.open(sys.argv[1]); print(round(r.getnframes()/r.getframerate(),1))" "$a/$f.wav") s)"
      for run in 1 2; do
        timed "$f mlx-whisper run $run" 1800 "$RES/wh-mlx-$f-$run.log" "$wpy" "$RES/mlxw.py" "$m" "$a/$f.wav" "$RES/$f.mlx.json"
        put "    $(grep '^transcribe' "$RES/wh-mlx-$f-$run.log")"
        timed "$f ail-llm --neural run $run" 1800 "$RES/wh-ne-$f-$run.log" \
          sh -c '"$1" whisper "$2" "$3" --vocab "$4" --words --json --hallucination-silence 2.0 --neural > "$5"' _ "$LLM" "$m" "$a/$f.wav" "$tik" "$RES/$f.ne.json"
        put "    $(grep -E '^whisper:|Core ML|failed' "$RES/wh-ne-$f-$run.log" | tail -2 | tr '\n' ' ')"
      done
      "$wpy" "$RES/cmp.py" "$RES/$f.ne.json" "$RES/$f.mlx.json" "$f ail-llm --neural vs mlx-whisper" 2>&1 | tee -a "$OUT"
    done
  fi
fi

put ""; put "done $(date -u), free disk $(free_gb) GB; logs in $RES"
echo; cat "$OUT"
