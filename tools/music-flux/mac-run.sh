#!/usr/bin/env bash
# Lane flux, Mac job (M2, internal disk): the image model as the engine runs it (mflux-generate-flux2 from the
# engine's .venv-img, --steps 4 --guidance 1.0 --low-ram, GPU) against `ail-llm flux` (CPU, and `--gpu`: the
# transformer on Metal), same model folder,
# prompt and seed (ail-llm draws MLX's own noise, so the pictures should match to about bf16 accuracy).
# 256x256 and 1024x1024 (the engine's size): wall time and peak memory, two runs each on a quiet Mac, and the
# 8-bit PSNR of ail-llm's picture against mflux's.
# Self-setting-up: clones and builds ail-llm (branch below), copies the model folder to the internal disk once
# (~4.6 GB; when under 15 GB would stay free it runs from the engine folder and says so). Needs nothing beside it.
# Usage: bash mac-run.sh [BRANCH]   (result: ~/ail-train-work/music-flux/result-HOST-DATE.md, printed at the end)
set -euo pipefail
branch="${1:-claude/project-thread-454w00}"
here="$(cd "$(dirname "$0")" && pwd)"
w="$HOME/ail-train-work/music-flux"; mkdir -p "$w"; cd "$w"
log() { echo "[$(date -u +%H:%M:%S)] $*" >&2; }
quiet() {
  while pgrep -f mac-gate >/dev/null 2>&1 || [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -ge 3 ]; do
    log "waiting for a quiet Mac (load $(sysctl -n vm.loadavg))"; sleep 60
  done
}
eng="$HOME/Documents/Projects/music/engine"
py="$eng/.venv-img/bin/python"
gen="$eng/.venv-img/bin/mflux-generate-flux2"
src="$eng/models/image/flux2-klein-4b-q4"
[ -x "$gen" ] || { echo "no $gen (engine image venv)"; exit 1; }
[ -d "$src" ] || { echo "no $src"; exit 1; }
model="$w/model"
if [ ! -d "$model/transformer" ]; then
  need=$(du -sk "$src" | awk '{print $1}')
  free=$(df -k "$HOME" | awk 'NR==2 {print $4}')
  if [ $((free - need)) -gt $((15 * 1024 * 1024)) ]; then
    log "copying the model to the internal disk"; rm -rf "$model.tmp"; cp -R "$src" "$model.tmp" && mv "$model.tmp" "$model"
  else
    log "not enough free disk to copy the model: running from $src"; model="$src"
  fi
fi
if [ ! -d Ail-LLM/.git ]; then git clone -q https://github.com/kksimp/Ail-LLM; fi
git -C Ail-LLM fetch -q origin "$branch" && git -C Ail-LLM checkout -q -B lane FETCH_HEAD
log "building ail-llm $(git -C Ail-LLM rev-parse --short HEAD)"; (cd Ail-LLM && ./run.sh build >/dev/null)
prompt="a red fox sitting in snow, album cover"
out="$w/result-$(hostname -s)-$(date -u +%Y-%m-%dT%H%MZ).md"
{
  echo "# flux lane Mac job, $(hostname -s), $(date -u)"
  echo "$(sysctl -n machdep.cpu.brand_string), $(sysctl -n hw.ncpu) cores, $(($(sysctl -n hw.memsize) / 1073741824)) GB; ail-llm $(git -C Ail-LLM rev-parse --short HEAD); mflux $($py -c 'import importlib.metadata as m; print(m.version("mflux"))'), mlx $($py -c 'import importlib.metadata as m; print(m.version("mlx"))'); model at $model"
  psnr() { $py -c "
import sys, numpy as np; from PIL import Image
a=np.asarray(Image.open(sys.argv[1]).convert('RGB')).astype(np.float64); m=np.asarray(Image.open(sys.argv[2]).convert('RGB')).astype(np.float64)
print('%s: ail-llm vs mflux picture 8-bit PSNR %.1f dB' % (sys.argv[3], 10*np.log10(255**2/max(((a-m)**2).mean(), 1e-9))))" "$@" || echo "$3: no PSNR (a picture is missing)"; }
  for size in 256 1024; do
    echo "## ${size}x${size}, seed 7, the engine's arguments"
    for rep in 1 2; do
      quiet
      rm -f "mflux$size.png"
      t0=$(python3 -c 'import time; print(time.time())')
      /usr/bin/time -l "$gen" --model "$model" --base-model flux2-klein-4b --prompt "$prompt" --steps 4 --guidance 1.0 --width $size --height $size --seed 7 --low-ram --output "mflux$size.png" > /dev/null 2> mlx.err || echo "mflux failed: $(tail -2 mlx.err)"
      echo "mflux run $rep: $(python3 -c "import time; print(f'{time.time() - $t0:.1f}')") s wall; $(grep -E 'maximum resident' mlx.err | xargs)"
      quiet
      /usr/bin/time -l Ail-LLM/build/ail-llm flux "$model" "$prompt" --seed 7 --size $size -o "ail$size.png" --verbose > ail.out 2> ail.err || echo "ail-llm failed: $(tail -2 ail.err)"
      echo "ail-llm run $rep: $(tr '\n' ' ' < ail.out); $(grep -E 'maximum resident' ail.err | xargs)"
      quiet
      /usr/bin/time -l Ail-LLM/build/ail-llm flux "$model" "$prompt" --seed 7 --size $size -o "ailg$size.png" --verbose --gpu > ail.out 2> ail.err || echo "ail-llm --gpu failed: $(tail -3 ail.err)"
      echo "ail-llm --gpu run $rep: $(tr '\n' ' ' < ail.out); $(grep -E 'maximum resident' ail.err | xargs)"
    done
    psnr "ail$size.png" "mflux$size.png" "$size CPU"
    psnr "ailg$size.png" "mflux$size.png" "$size --gpu"
    psnr "ailg$size.png" "ail$size.png" "$size --gpu vs CPU (ail-llm vs mflux reads as ail-llm --gpu vs ail-llm CPU)"
  done
} > "$out" 2>&1
cp "$out" "$here/" 2>/dev/null || true
cat "$out"
