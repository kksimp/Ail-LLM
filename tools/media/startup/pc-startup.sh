#!/usr/bin/env bash
# What each music command with --gpu does before its first work on an NVIDIA card: opening the device, compiling kernels,
# making buffers, copying weights, and the program's own time. For WSL2 on Eva's PC (RTX 3070), or any Linux with an
# NVIDIA driver (CUSHIM_REAL=/path/to/libcuda.so.1).
# Book: the GPU, 12 threads, 6 GB of memory, about 25 minutes (downloads up to 9 GB the first time). PC otherwise idle.
# Everything in ~/ail-work/startup; model files of other music lanes under ~/ail-work are read where they are. Installs
# nothing, changes no setting, uses a kernel cache of its own. Deletes only that cache and the outputs it wrote.
# Run from the job commit's folder: bash tools/media/startup/pc-startup.sh   (beside it: bin/). ONLY="demucs whisper" picks.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${WORK:-$HOME/ail-work/startup}"; ONLY="${ONLY:-demucs whisper fa seedvc ace esrgan clap dereverb jit}"
ROOT="${ROOT:-$HOME/ail-work}"
RES="$WORK/results-$(date -u +%Y%m%dT%H%MZ)"; M="$WORK/models"; O="$RES/out"; mkdir -p "$O" "$M" "$WORK/bin"
log() { echo "[$(date +%T)] $*" | tee -a "$RES/summary.txt"; }
wants() { [[ " $ONLY " == *" $1 "* ]]; }
export AIL_GPU=cuda CUSHIM_REAL="${CUSHIM_REAL:-/usr/lib/wsl/lib/libcuda.so.1}"
log "host $(hostname), $(nvidia-smi --query-gpu=name,driver_version,memory.used,utilization.gpu --format=csv,noheader 2>/dev/null), $(nproc) threads, load $(cut -d' ' -f1-3 /proc/loadavg)"
for b in old new; do xz -dc "$HERE/bin/$b.xz" >"$WORK/bin/$b" && chmod +x "$WORK/bin/$b" || { log "no binary $b"; exit 1; }; done
mkdir -p "$WORK/shim"; cp "$HERE/bin/libcuda.so.1" "$WORK/shim/"; cp "$HERE/bin/jit" "$WORK/bin/"
OLD="$WORK/bin/old"; NEW="$WORK/bin/new"
# clap and dereverb have --gpu only in Ail-LLM PR 597: the small-audio lane's build, where it is
SA="${SA:-$ROOT/small-audio-gpu/Ail-LLM/build/ail-llm}"

# have NAME MIN_BYTES URL: $M/NAME, a link to another lane's file of that name (with its folder, where NAME has one: many models are a model.safetensors), or the download
have() {
    [ -s "$M/$1" ] && return 0
    local f; f="$(find "$ROOT" -maxdepth 5 -path "*/$1" -size "+$2c" -not -path "$WORK/*" 2>/dev/null | head -1)"
    mkdir -p "$(dirname "$M/$1")"
    if [ -n "$f" ]; then ln -sf "$f" "$M/$1"; log "using $f"; return 0; fi
    curl -fsSL --retry 6 --retry-delay 20 --retry-all-errors -C - -o "$M/$1.part" "$3" && mv "$M/$1.part" "$M/$1" || { log "no $1"; return 1; }
}
H=https://huggingface.co
have jfk.wav 100000 https://raw.githubusercontent.com/ggml-org/whisper.cpp/master/samples/jfk.wav
python3 - "$M/song20.wav" <<'PY'
import array, math, random, sys, wave
random.seed(1); r = 44100; a = array.array("h")
for i in range(20 * r):
    t = i / r; k = t % 0.5
    v = 0.3 * math.sin(2 * math.pi * 55 * t) + 0.2 * math.sin(2 * math.pi * 440 * t * (1 + 0.003 * math.sin(6 * t))) + 0.4 * math.exp(-30 * k) * random.uniform(-1, 1)
    a.append(int(20000 * v)); a.append(int(18000 * v))
w = wave.open(sys.argv[1], "wb"); w.setnchannels(2); w.setsampwidth(2); w.setframerate(r); w.writeframes(a.tobytes()); w.close()
PY

# split NAME TRACE: the trace of cushim.c up to the first run of kernels that follows the last big stretch of loading
split() {
    awk -v name="$1" '
        { at = $1; k = $2; n = $3; ms = $4; mb = $5; end = at + ms }
        k == "run" && !first { first = at; for (x in t) { bt[x] = t[x]; bn[x] = c[x]; bm[x] = m[x] } }
        { t[k] += ms; c[k] += n; m[k] += mb; if (!began) { began = 1; b0 = at } if (end > last) last = end }
        END {
            own = first - b0 - bt["open"] - bt["kernels"] - bt["buffers"] - bt["copies-in"]
            printf "%-26s before the driver %5d | then to the first work %5d: open %4d, kernels %5d (%d, %.1f MB), buffers %4d (%d, %d MB), copies %5d (%d, %d MB), own %4d | whole run to %6d: kernels %5d (%d), buffers %4d, copies %5d, launches %d\n", name, b0, first - b0, bt["open"], bt["kernels"], bn["kernels"], bm["kernels"], bt["buffers"], bn["buffers"], bm["buffers"], bt["copies-in"], bn["copies-in"], bm["copies-in"], own, last, t["kernels"], c["kernels"], t["buffers"], t["copies-in"], c["run"]
        }' "$2"
}
# start NAME CMD...: through the shim, first with an empty kernel cache, then twice with it filled (ms)
start() {
    local n="$1"; shift; local c="$WORK/cache-$n" i
    rm -rf "$c"; mkdir -p "$c" "$RES/ptx-$n"
    for i in first again again2; do
        local p=""; [ $i = first ] && p="$RES/ptx-$n"
        ( export CUDA_CACHE_PATH="$c" CUSHIM_OUT="$RES/$n-$i.trace" LD_LIBRARY_PATH="$WORK/shim"; [ -n "$p" ] && export CUSHIM_PTX="$p"
          timeout 600 "$@" ) >"$RES/$n-$i.log" 2>&1 </dev/stdin || log "$n $i: exit $? $(tail -1 "$RES/$n-$i.log" | cut -c1-200)"
        [ -s "$RES/$n-$i.trace" ] && split "$n $i" "$RES/$n-$i.trace" | tee -a "$RES/summary.txt"
    done
}
# wall NAME CMD...: seconds of the whole command, no shim
wall() {
    local n="$1" a b; shift; a=$(date +%s%N)
    timeout 600 "$@" >"$RES/$n.log" 2>&1 || log "$n: exit $?"
    b=$(date +%s%N); echo "$n $(((b - a) / 1000000))" >>"$RES/wall.txt"
}
same() { local a b; a="$(cat $1 | sha256sum)"; b="$(cat $2 | sha256sum)"; [ "$a" = "$b" ] && log "$3: same bytes, old and new" || log "$3: DIFFERENT bytes, old and new"; }

if wants demucs && have htdemucs.safetensors 80000000 $H/adefossez/HTDemucs/resolve/main/955717e8.safetensors; then
    for b in old new; do start demucs-$b "$WORK/bin/$b" demucs "$M/htdemucs.safetensors" "$M/song20.wav" --gpu -o "$O/demucs-$b"; done
    for r in 1 2 3 4; do for b in old new; do wall demucs-$b "$WORK/bin/$b" demucs "$M/htdemucs.safetensors" "$M/song20.wav" --gpu -o "$O/demucs-$b"; done; done
    same "$O/demucs-old/*.wav" "$O/demucs-new/*.wav" demucs
fi
if wants whisper && have whisper/weights.safetensors 1600000000 $H/mlx-community/whisper-large-v3-turbo/resolve/main/weights.safetensors &&
    have whisper/multilingual.tiktoken 800000 https://raw.githubusercontent.com/openai/whisper/main/whisper/assets/multilingual.tiktoken; then
    [ -s "$M/whisper/config.json" ] || curl -fsSL --retry 6 -o "$M/whisper/config.json" $H/mlx-community/whisper-large-v3-turbo/resolve/main/config.json
    A=(whisper "$M/whisper" "$M/jfk.wav" --json --vocab "$M/whisper/multilingual.tiktoken" --language en --no-condition --words --gpu)
    cat "$M/whisper/weights.safetensors" >/dev/null
    for b in old new; do start whisper-$b "$WORK/bin/$b" "${A[@]}"; done
    for r in 1 2 3; do wall whisper-old "$OLD" "${A[@]}"; for t in 1 2 4 8; do AIL_LLM_UP_TASKS=$t wall whisper-new-$t "$NEW" "${A[@]}"; done; done
    "$OLD" "${A[@]}" >"$O/w-old.json" 2>/dev/null; "$NEW" "${A[@]}" >"$O/w-new.json" 2>/dev/null; same "$O/w-old.json" "$O/w-new.json" whisper
fi
if wants fa && have w2v/model.safetensors 370000000 $H/facebook/wav2vec2-base-960h/resolve/main/model.safetensors; then
    echo '{"ws":0,"we":8,"words":["AND","SO","MY","FELLOW","AMERICANS"]}' >"$O/fa.jsonl"
    start fa bash -c '"$1" fa-serve "$2" "$3" --gpu <"$4"' _ "$NEW" "$M/w2v/model.safetensors" "$M/jfk.wav" "$O/fa.jsonl"
fi
if wants seedvc; then
    if ! have seedvc.safetensors 1900000000 none 2>/dev/null; then
        have DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth 800000000 $H/Plachta/Seed-VC/resolve/main/DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth
        have campplus_cn_common.bin 20000000 $H/funasr/campplus/resolve/main/campplus_cn_common.bin
        have bigvgan_generator.pt 480000000 $H/nvidia/bigvgan_v2_44khz_128band_512x/resolve/main/bigvgan_generator.pt
        have rmvpe.pt 180000000 $H/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt
        mkdir -p "$M/whisper-small"; for f in config.json model.safetensors; do [ -s "$M/whisper-small/$f" ] || curl -fsSL --retry 6 -o "$M/whisper-small/$f" $H/openai/whisper-small/resolve/main/$f; done
        "$NEW" seedvc weights "$M/seedvc.safetensors" --dit "$M"/DiT_seed*.pth --speaker "$M/campplus_cn_common.bin" --vocoder "$M/bigvgan_generator.pt" --pitch "$M/rmvpe.pt" --content "$M/whisper-small" >"$RES/seedvc-weights.log" 2>&1 || log "no seedvc weights: $(tail -1 "$RES/seedvc-weights.log")"
    fi
    [ -s "$M/seedvc.safetensors" ] && start seedvc "$NEW" seedvc convert "$M/seedvc.safetensors" "$M/jfk.wav" "$M/jfk.wav" "$O/vc.wav" --steps 30 --gpu
fi
if wants ace; then
    ok=1; for f in acestep-v15-turbo-Q8_0.gguf Qwen3-Embedding-0.6B-Q8_0.gguf vae-BF16.gguf; do have $f 100000000 $H/Serveurperso/ACE-Step-1.5-GGUF/resolve/main/$f || ok=0; done
    echo '{"synth_model": "acestep-v15-turbo-Q8_0.gguf", "caption": "indie pop, drums", "lyrics": "[Verse]\nhello there my friend", "duration": 30, "bpm": 120, "keyscale": "C major", "timesignature": "4", "vocal_language": "en", "seed": 1, "inference_steps": 8, "output_format": "wav16"}' >"$O/song.json"
    [ $ok = 1 ] && (cd "$O" && start ace "$NEW" ace-synth --models "$M" --request song.json --vae-chunk 256 --vae-overlap 32 --device MTL0)
fi
if wants esrgan; then
    E="$(find "$ROOT" -maxdepth 6 -name realesrgan-x4plus.bin 2>/dev/null | head -1)"
    if [ -z "$E" ]; then
        mkdir -p "$M/esrgan" && curl -fsSL --retry 6 -o "$M/esrgan.zip" https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-ubuntu.zip &&
            python3 -c "import sys, zipfile; z = zipfile.ZipFile(sys.argv[1]); [open(sys.argv[2] + '/' + n.split('/')[-1], 'wb').write(z.read(n)) for n in ('models/realesrgan-x4plus.param', 'models/realesrgan-x4plus.bin', 'input.jpg')]" "$M/esrgan.zip" "$M/esrgan"
        E="$M/esrgan/realesrgan-x4plus.bin"
    fi
    python3 - "$M/pic.png" <<'PY'
import struct, sys, zlib
n = 256
raw = b"".join(b"\0" + bytes(v for x in range(n) for v in (x ^ y, (x * y) >> 8, 255 - x)) for y in range(n))
c = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
open(sys.argv[1], "wb").write(b"\x89PNG\r\n\x1a\n" + c(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 2, 0, 0, 0)) + c(b"IDAT", zlib.compress(raw)) + c(b"IEND", b""))
PY
    start esrgan "$NEW" esrgan "${E%.bin}" "$M/pic.png" "$O/big.png" --gpu
fi
if [ -x "$SA" ]; then
    C="$ROOT/small-audio-gpu/clap"; D="$ROOT/small-audio-gpu/dereverb-room.fp16.onnx"
    wants clap && [ -s "$C/model.safetensors" ] && start clap "$SA" clap "$C" "$M/jfk.wav" --gpu
    wants dereverb && [ -s "$D" ] && start dereverb "$SA" dereverb "$D" "$M/song20.wav" "$O/dry.wav" --gpu
elif wants clap || wants dereverb; then log "clap and dereverb left out: no build of PR 597 at $SA"; fi

[ -s "$RES/wall.txt" ] && { log "whole command, no shim, seconds: every run, sorted"; sort "$RES/wall.txt" | awk '{ if ($1 != p) { if (p) print s; p = $1; s = "  " p ":" } s = s sprintf(" %.2f", $2 / 1000) } END { print s }' | tee -a "$RES/summary.txt"; }
if wants jit; then
    log "compiling a command's kernels with the driver's cache off, one after another and side by side"
    for d in "$RES"/ptx-*; do
        ls "$d"/*.ptx >/dev/null 2>&1 || continue
        echo "  $(basename "$d"): $(CUDA_CACHE_DISABLE=1 timeout 300 "$WORK/bin/jit" "$d"/*.ptx 2>&1 | tr '\n' ';')" | tee -a "$RES/summary.txt"
    done
fi
rm -rf "$WORK"/cache-* "$O"
log "done: $RES/summary.txt"
