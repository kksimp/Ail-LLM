#!/usr/bin/env bash
# Cover-art image model on a quiet Mac: mflux (the engine's own command) and `ail-llm flux --gpu`, alternating.
# Usage: EXE=/path/to/ail-llm [SIZES="256 1024"] [REPS=2] bash flux-1222.sh
# Copies the model (about 4.3 GB) to the internal disk once, and only when 10 GB stay free. Deletes nothing.
set -uo pipefail
EXE="${EXE:?EXE=ail-llm binary}"; SIZES="${SIZES:-256 1024}"; REPS="${REPS:-2}"
eng="${ENGINE:-$HOME/Documents/Projects/music/engine}"
py="$eng/.venv-img/bin/python"; gen="$eng/.venv-img/bin/mflux-generate-flux2"; src="$eng/models/image/flux2-klein-4b-q4"
w="$HOME/ail-train-work/music-flux"; model="$w/model"; res="$w/results-$(date -u +%Y%m%dT%H%MZ)"
[ -x "$EXE" ] && [ -x "$gen" ] && [ -d "$src" ] || { echo "missing: $EXE, $gen or $src"; exit 1; }
mkdir -p "$res"
free_kb() { df -k "$HOME" | awk 'NR==2{print $4}'; }
if [ ! -d "$model/transformer" ]; then
  need=$(du -skL "$src" | awk '{print $1}')
  [ $(($(free_kb) - need)) -gt $((10 * 1048576)) ] || { echo "not enough free disk: need $need KB, free $(free_kb) KB"; exit 1; }
  [ -e "$model.tmp" ] && { echo "$model.tmp is left from an earlier run; look at it first"; exit 1; }
  cp -RL "$src" "$model.tmp" && mv "$model.tmp" "$model" || exit 1
fi
diff -rq "$src" "$model" && echo "model copy identical to the original"
echo "ail-llm $(shasum -a 256 "$EXE" | cut -c1-12); mflux $("$py" -c 'import importlib.metadata as m; print(m.version("mflux"), "mlx", m.version("mlx"))'); free $(($(free_kb) / 1048576)) GB"
prompt="a red fox sitting in snow, album cover"
one() { # label log cmd...
  local label="$1" lf="$2"; shift 2
  [ "$(free_kb)" -gt $((10 * 1048576)) ] || { echo "STOP: under 10 GB free"; exit 1; }
  /usr/bin/time -l "$@" > "$lf" 2>&1; local rc=$?
  echo "$label: exit $rc, wall $(awk '$2=="real"{print $1}' "$lf") s, peak $(awk '/maximum resident/{print int($1/1048576)}' "$lf") MB, footprint $(awk '/peak memory footprint/{print int($1/1048576)}' "$lf") MB, load $(sysctl -n vm.loadavg), $(sysctl -n vm.swapusage)"
  [ $rc = 0 ] || tail -5 "$lf"
}
for size in $SIZES; do
  echo "== ${size}x${size}, 4 steps, guidance 1.0, seed 7"
  for r in $(seq 1 "$REPS"); do
    one "mflux run $r" "$res/mflux-$size-$r.log" "$gen" --model "$model" --base-model flux2-klein-4b --prompt "$prompt" --steps 4 --guidance 1.0 --width "$size" --height "$size" --seed 7 --low-ram --output "$res/mflux-$size-$r.png"
    one "ail-llm --gpu run $r" "$res/ail-$size-$r.log" "$EXE" flux "$model" "$prompt" --seed 7 --size "$size" --steps 4 -o "$res/ail-$size-$r.png" --verbose --gpu
    sed -n '/real.*user/q;p' "$res/ail-$size-$r.log" | tail -12 | sed 's/^/    /'
  done
  shasum -a 256 "$res"/ail-$size-*.png | cut -c1-16
  "$py" - "$res/ail-$size-1.png" "$res/mflux-$size-1.png" <<'P'
import sys, numpy as np
from PIL import Image
a, b = (np.asarray(Image.open(p).convert("RGB")).astype(float) for p in sys.argv[1:])
print("  picture against mflux's: %.1f dB (8-bit PSNR)" % (10 * np.log10(255**2 / max(((a - b) ** 2).mean(), 1e-9))))
P
done
echo "done: $res"
