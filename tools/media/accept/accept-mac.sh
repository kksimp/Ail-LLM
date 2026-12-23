#!/usr/bin/env bash
# accept.sh for a Mac: every ail-llm command Lyric Studio runs, on Metal against ail-llm's own CPU path, and with a GPU
# that cannot be opened. The CPU path is checked against the reference programs on Linux (accept.sh), so none is needed.
#   tools/media/accept/accept-mac.sh                     short inputs, a few seconds each (3 to 5 s of a song)
#   SIZES="quick main" tools/media/accept/accept-mac.sh  then the main cases, 10 to 60 s each
#   PARTS="esrgan demucs" ... only these: fa esrgan demucs dereverb clap whisper chat seedvc ace-lm ace-synth flux
# EXE: a built ail-llm (default build/ail-llm, built when missing: 7.5 GB of memory). WORK (default
# ~/ail-train-work/accept) keeps the inputs, a Python environment (numpy, scipy, soundfile, pillow; about 250 MB) and
# the results; each run writes into a new folder of WORK/out. Models: links to the copies on the internal disk; a part
# whose model is not there is skipped, and nothing is copied. MODEL_DIRS adds a folder to look in.
# Deletes nothing. Before each part, and every 5 s during it, it stops with under 10 GB free or with Discord open, and
# it stops ail-llm past 7 GB of memory.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../../.." && pwd)"
W="${WORK:-$HOME/ail-train-work/accept}"
M="$W/models"; a="$W/audio"
mkdir -p "$M"/{demucs,dereverb,whisper,w2v,esrgan,ace,flux} "$a" "$W/out"
LOG="$W/result-$(date -u +%Y%m%dT%H%MZ).txt"
say() { echo "$*" | tee -a "$LOG"; }
MIN_GB="${MIN_GB:-10}" MAX_MB="${MAX_MB:-7168}"

why_stop() {
    [ "$(df -g "$HOME" | awk 'NR==2{print $4}')" -ge "$MIN_GB" ] || { echo "under $MIN_GB GB free"; return; }
    if pgrep -x Discord >/dev/null; then echo "Discord is open"; fi
}
ready() { local w; w="$(why_stop)"; [ -z "$w" ] || { say "STOP: $w"; exit 1; }; }
ready

EXE="${EXE:-$root/build/ail-llm}"
[ -x "$EXE" ] || (cd "$root" && ./run.sh build) >"$W/build.log" 2>&1 || { say "the build failed, see $W/build.log"; exit 1; }
say "ail-llm $(shasum -a 256 "$EXE" | cut -c1-16) at $(git -C "$root" rev-parse --short HEAD), $(sysctl -n machdep.cpu.brand_string), macOS $(sw_vers -productVersion), load $(sysctl -n vm.loadavg)"
py="$W/venv/bin/python"
if [ ! -e "$W/venv/ready" ]; then
    python3 -m venv "$W/venv" && "$py" -m pip -q install numpy scipy soundfile pillow && touch "$W/venv/ready" || { say "no Python environment"; exit 1; }
fi

# the inputs: a sung carol, a speech (public domain) and a synthetic band
fetch() { [ -s "$1" ] || { curl -sSfL --retry 5 -o "$1.part" "$2" && mv "$1.part" "$1"; }; }
fetch "$a/jfk.wav" https://raw.githubusercontent.com/ggml-org/whisper.cpp/master/samples/jfk.wav || { say "no jfk.wav"; exit 1; }
fetch "$a/carol.mp3" https://archive.org/download/christmascarols_2015_1512_librivox/ccc15_03_gotellonmountain_64kb.mp3 || { say "no carol"; exit 1; }
fetch "$a/speech.mp3" https://archive.org/download/count_monte_cristo_0711_librivox/count_of_monte_cristo_001_dumas_64kb.mp3 || { say "no speech"; exit 1; }
[ -s "$a/carol44.wav" ] || afconvert -f WAVE -d LEI16@44100 -c 1 "$a/carol.mp3" "$a/carol44.wav" || exit 1
[ -s "$a/speech600.wav" ] || afconvert -f WAVE -d LEI16@44100 -c 1 "$a/speech.mp3" "$a/speech600.wav" || exit 1
[ -s "$a/song20.wav" ] || "$py" "$here/band.py" "$a/song20.wav" || exit 1

# the models: links to files on the disk the home folder is on
disk="$(df -P "$HOME" | awk 'NR==2{print $1}')"
real() { "$py" -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$1"; }
inside() { local p; p="$(real "$1")"; [ -s "$p" ] && [ "$(df -P "$p" | awk 'NR==2{print $1}')" = "$disk" ]; }
dirs=()
while IFS= read -r d; do [ -n "$d" ] && [ -d "$d" ] && dirs+=("$d"); done <<D
${MODEL_DIRS:-}
$HOME/ail-train-work
$HOME/.cache/demucs-mlx
$HOME/.cache/huggingface/hub
$HOME/.cache/torch/hub
$HOME/Library/Application Support/Lyric Studio
D
list="$W/files.txt"
find -x "${dirs[@]}" \( -name .git -o -name .native -o -path "$W" \) -prune -o \( -type f -o -type l \) \
    \( -name '*.safetensors' -o -name '*.gguf' -o -name '*.onnx' -o -name '*.bin' -o -name '*.param' -o -name '*.tiktoken' -o -name '*.json' \) -print 2>/dev/null >"$list"
# link DEST PATTERN: the first file on the internal disk whose path matches
link() {
    [ -e "$M/$1" ] && inside "$M/$1" && return 0
    local f
    while IFS= read -r f; do inside "$f" && { ln -sfn "$(real "$f")" "$M/$1"; return 0; }; done < <(grep -E -- "$2" "$list")
    return 1
}
# whole DEST PATTERN: the folder of the first file that matches, as a link (its files may be links themselves)
whole() {
    [ -e "$M/$1" ] && return 0
    local f
    while IFS= read -r f; do inside "$f" && { ln -sfn "$(dirname "$f")" "$M/$1"; return 0; }; done < <(grep -E -- "$2" "$list")
    return 1
}
have() {
    local fx='/(music-flux/model|flux2-klein[^/]*)'
    case "$1" in
    demucs) link demucs/htdemucs.safetensors '/htdemucs\.safetensors$' ;;
    clap) whole clap '/clap/model\.safetensors$|larger_clap_general/.*/model\.safetensors$' ;;
    dereverb) link dereverb/dereverb-room.fp16.onnx '/dereverb-room\.fp16\.onnx$' ;;
    whisper) link whisper/weights.safetensors '/[^/]*whisper[^/]*/(.*/)?weights\.safetensors$' && link whisper/config.json 'whisper-large-v3-turbo.*/config\.json$|/whisper/config\.json$' &&
        link whisper/multilingual.tiktoken '/multilingual\.tiktoken$' ;;
    fa) link w2v/model.safetensors 'wav2vec2[^/]*/(.*/)?model\.safetensors$|/w2v/model\.safetensors$|/wav2vec2[^/]*\.safetensors$|/aligner-mac/model\.safetensors$' ;;
    esrgan) link esrgan/realesrgan-x4plus.param '/realesrgan-x4plus\.param$' && link esrgan/realesrgan-x4plus.bin '/realesrgan-x4plus\.bin$' ;;
    ace-lm) link ace/acestep-5Hz-lm-0.6B-Q8_0.gguf '/acestep-5Hz-lm-0\.6B-Q8_0\.gguf$' ;;
    ace-synth) link ace/Qwen3-Embedding-0.6B-Q8_0.gguf '/Qwen3-Embedding-0\.6B-Q8_0\.gguf$' && link ace/vae-BF16.gguf '/vae-BF16\.gguf$' &&
        link ace/acestep-v15-turbo-Q8_0.gguf '/acestep-v15-turbo-Q8_0\.gguf$' ;;
    seedvc) link voice.ail.safetensors '/[^/]*(voice|seedvc|seed-vc)[^/]*\.safetensors$' ;;
    chat) whole q35 'Qwen3\.5-4B[^/]*/(.*/)?model[^/]*\.safetensors$|/lyric-q35/model/(.*/)?model[^/]*\.safetensors$' ;;
    flux) whole flux/transformer "$fx/transformer/[^/]*\.safetensors\$" && whole flux/text_encoder "$fx/text_encoder/[^/]*\.safetensors\$" &&
        whole flux/vae "$fx/vae/[^/]*\.safetensors\$" && whole flux/tokenizer "$fx/tokenizer/tokenizer\.json\$" ;;
    esac
}
# the bigger ones, for the main cases, where they are on the internal disk
if [[ " ${SIZES:-quick} " == *" main "* ]]; then
    for f in acestep-5Hz-lm-4B-Q6_K acestep-v15-sft-Q8_0 acestep-v15-base-Q8_0; do link "ace/$f.gguf" "/$f\.gguf$" || true; done
fi

kids() { local p; for p in $(pgrep -P "$1"); do echo "$p"; kids "$p"; done; }
part() { # size name
    local pid why="" r quick=()
    ready
    [ "$1" = quick ] && quick=(--quick)
    "$py" "$here/accept.py" --work "$W" --exe "$EXE" --gpu --no-ref --only "$2" ${quick[@]+"${quick[@]}"} >"$W/part.txt" 2>&1 &
    pid=$!
    while kill -0 $pid 2>/dev/null; do
        sleep 5
        why="$(why_stop)"
        r=$(for p in $(kids $pid); do ps -o rss= -p "$p"; done | awk '{s+=$1} END{print int(s/1024)}')
        [ "${r:-0}" -gt "$MAX_MB" ] && why="$2 takes $r MB"
        if [ -n "$why" ]; then kill $(kids $pid) $pid 2>/dev/null; break; fi
    done
    wait $pid 2>/dev/null
    say "== $2, $1, load $(sysctl -n vm.loadavg)"
    grep -v 'checks passed$' "$W/part.txt" | tee -a "$LOG"
    case "$why" in "") ;; *MB) say "FAIL $2: stopped, $why" ;; *) say "STOP: $why"; exit 1 ;; esac
}
for size in ${SIZES:-quick}; do
    for k in ${PARTS:-fa esrgan demucs dereverb clap whisper chat seedvc ace-lm ace-synth flux}; do
        if have "$k"; then part "$size" "$k"; else say "== $k: no model on the internal disk, skipped"; fi
    done
done
say "$(grep -c '^ok ' "$LOG") checks passed, $(grep -c '^FAIL' "$LOG") failed: $LOG"
