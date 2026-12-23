#!/usr/bin/env bash
# Every ail-llm command Lyric Studio runs, with its own arguments and the real models, against the reference programs
# (accept.py, refs.py). Sets itself up on Linux: the reference packages in WORK/venv, acestep.cpp at the engine's
# commit, the models from Hugging Face and public-domain recordings, about 35 GB of disk with everything. Then:
#   tools/media/accept/accept.sh [--only demucs,clap,...] [--edge] [--long]
# WORK (default ~/ail-llm-accept) keeps it all, the references' answers too. ONLY_SETUP=1 stops after the setup.
# Fetches only what the asked commands need. ENGINE: Lyric Studio's old Python engine folder (clap_tags.py,
# vocalpolish.py), needed for clap and dereverb. A model already in WORK/models is used as it is.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../../.." && pwd)"
W="${WORK:-$HOME/ail-llm-accept}"
M="$W/models"
mkdir -p "$M" "$W/audio"
only=all
for ((i = 1; i <= $#; i++)); do
    if [ "${!i}" = --only ]; then j=$((i + 1)); only="${!j}"; fi
done
wants() { [ "$only" = all ] || [[ ",$only," == *",$1,"* ]]; }

[ -x "$root/build/ail-llm" ] || (cd "$root" && ./run.sh build)

py="$W/venv/bin/python"
if [ ! -e "$W/venv/ready" ]; then
    python3 -m venv "$W/venv"
    "$py" -m pip -q install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
    "$py" -m pip -q install numpy scipy soundfile librosa julius demucs "transformers<5" safetensors onnxruntime openai-whisper ncnn pillow huggingface_hub munch einops pyyaml matplotlib
    touch "$W/venv/ready"
fi

# get REPO FILE DEST: one file of a Hugging Face model, once
get() {
    [ -s "$M/$3" ] && return
    mkdir -p "$(dirname "$M/$3")"
    curl -sSfL --retry 8 --retry-delay 20 --retry-all-errors -o "$M/$3.part" "https://huggingface.co/$1/resolve/main/$2"
    mv "$M/$3.part" "$M/$3"
}
# all REPO DEST [exclude...]: a whole one
all() {
    [ -e "$M/$2/.done" ] && return
    "$py" - "$1" "$M/$2" "${@:3}" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir=sys.argv[2], ignore_patterns=[".gitattributes", "*.md", *sys.argv[3:]])
PY
    touch "$M/$2/.done"
}

# recordings: a sung carol and a chapter read aloud (LibriVox), a speech, and a synthetic band
a="$W/audio"
wav() { [ -s "$a/$1" ] || { curl -sSfL -o "$a/$1.mp3" "$2"; ffmpeg -loglevel fatal -y -i "$a/$1.mp3" "${@:3}" -ac 1 "$a/$1"; }; }
wav carol44.wav https://archive.org/download/christmascarols_2015_1512_librivox/ccc15_03_gotellonmountain_64kb.mp3 -ar 44100
wav speech600.wav https://archive.org/download/count_monte_cristo_0711_librivox/count_of_monte_cristo_001_dumas_64kb.mp3 -t 600 -ar 44100
[ -s "$a/jfk.wav" ] || curl -sSfL -o "$a/jfk.wav" https://raw.githubusercontent.com/ggml-org/whisper.cpp/master/samples/jfk.wav
[ -s "$a/song20.wav" ] || "$py" "$here/band.py" "$a/song20.wav"

if wants demucs && [ ! -e "$M/demucs/htdemucs.safetensors" ]; then get adefossez/HTDemucs 955717e8.safetensors demucs/htdemucs.safetensors; fi
if wants clap; then for f in config.json pytorch_model.bin merges.txt vocab.json tokenizer.json tokenizer_config.json special_tokens_map.json preprocessor_config.json; do get laion/larger_clap_general $f clap/$f; done; fi
if wants dereverb; then get audiojs/dereverb-room dereverb-room.fp16.onnx dereverb/dereverb-room.fp16.onnx; fi
if wants whisper || wants fa; then
    for f in config.json weights.safetensors; do get mlx-community/whisper-large-v3-turbo $f whisper/$f; done
    [ -s "$M/whisper/multilingual.tiktoken" ] || cp "$("$py" -c 'import os, whisper; print(os.path.dirname(whisper.__file__))')/assets/multilingual.tiktoken" "$M/whisper/"
fi
if wants fa; then get facebook/wav2vec2-base-960h model.safetensors w2v/model.safetensors; fi
if wants esrgan && [ ! -s "$M/esrgan/realesrgan-x4plus.bin" ]; then
    mkdir -p "$M/esrgan"
    curl -sSfL -o "$W/esrgan.zip" https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-ubuntu.zip
    "$py" -c "import sys, zipfile; z = zipfile.ZipFile(sys.argv[1]); [open(sys.argv[2] + '/' + n.split('/')[-1], 'wb').write(z.read(n)) for n in ('models/realesrgan-x4plus.param', 'models/realesrgan-x4plus.bin', 'input.jpg')]" "$W/esrgan.zip" "$M/esrgan"
fi
if wants ace-lm || wants ace-synth; then
    for f in Qwen3-Embedding-0.6B-Q8_0 vae-BF16 acestep-5Hz-lm-0.6B-Q8_0 acestep-v15-turbo-Q8_0 acestep-5Hz-lm-4B-Q6_K acestep-v15-sft-Q8_0 acestep-v15-base-Q8_0; do
        get Serveurperso/ACE-Step-1.5-GGUF $f.gguf ace/$f.gguf
    done
    if [ ! -x "$W/acestep.cpp/build/ace-synth" ]; then
        [ -d "$W/acestep.cpp" ] || git clone -q https://github.com/ServeurpersoCom/acestep.cpp "$W/acestep.cpp"
        (cd "$W/acestep.cpp" && git checkout -q de858d8 && git submodule -q update --init --depth 1
         # the engine's patch: a lego region is spliced like a repaint's (else the output is the source)
         sed -i 's/^    if (s.is_repaint) {$/    if (s.is_repaint || s.is_lego_region) {/' src/pipeline-synth-ops.cpp
         cmake -B build -DGGML_BLAS=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null && cmake --build build -j4 --target ace-lm ace-synth >/dev/null)
    fi
fi
if wants seedvc; then
    for f in DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth config_dit_mel_seed_uvit_whisper_base_f0_44k.yml; do get Plachta/Seed-VC $f seedvc/$f; done
    get funasr/campplus campplus_cn_common.bin seedvc/campplus_cn_common.bin
    get lj1995/VoiceConversionWebUI rmvpe.pt seedvc/rmvpe.pt
    all nvidia/bigvgan_v2_44khz_128band_512x seedvc/bigvgan '*discriminator*' '*3msteps*'
    all openai/whisper-small seedvc/whisper-small '*.bin' '*.h5' '*.msgpack'
    if [ ! -d "$W/seedvc-space" ]; then
        "$py" -c "import sys; from huggingface_hub import snapshot_download as d; d('Plachta/Seed-VC', repo_type='space', local_dir=sys.argv[1], ignore_patterns=['*.pyc', '*.o', '*.lib', '*.exp', '*ninja*', '*.bin'])" "$W/seedvc-space"
    fi
fi
if wants chat; then
    all mlx-community/Qwen3.5-4B-MLX-4bit q35
    if [ ! -e "$W/mlxv/ready" ]; then python3 -m venv "$W/mlxv"; "$W/mlxv/bin/pip" -q install "mlx[cpu]" mlx-lm; touch "$W/mlxv/ready"; fi
fi
if wants flux; then all mflux-community/flux2-klein-4b-mflux-q4 flux; fi
[ "${ONLY_SETUP:-0}" = 1 ] && exit 0

export ENGINE="${ENGINE:-}" ACESTEP="$W/acestep.cpp/build" SEEDVC="$W/seedvc-space" SEEDVC_CKPT="$M/seedvc" MLX_PYTHON="$W/mlxv/bin/python" MLX_DISABLE_COMPILE=1
exec "$py" "$here/accept.py" --work "$W" "$@"
