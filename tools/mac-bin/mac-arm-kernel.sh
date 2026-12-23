#!/usr/bin/env bash
# Why the CPU word aligner may be slower on the M2 since Ail-LLM 608: the ARM64 kernel of mm32_conv (ld1r loads against plain
# ones), or its larger tasks (96 rows against 48). Reads files, writes only its own work folder; no network, no GPU.
#   TGZ=/path/mac-arm-kernel.tgz [OLD=/path/to/ail-llm of 548c68b2] bash mac-arm-kernel.sh
#   booking: 4 cores, 1500 MB, 10 minutes, no GPU, quiet YES
set -euo pipefail
SHA=000a1c7f6d41455994cab65b2d1955721f4d46f3d3ebb3e3d8f15bc275eb57e6
src="${SRC:-$HOME/ail-train-work/aligner-mac}"; w="${WORK:-$HOME/ail-train-work/aligner-arm-kernel}"; mkdir -p "$w"
sha() { if command -v shasum >/dev/null; then shasum -a 256 "$1"; else sha256sum "$1"; fi | cut -d' ' -f1; }
[ "$(sha "$TGZ")" = "$SHA" ] || { echo "the archive has another sha256 than expected" >&2; exit 2; }
for f in model.safetensors audio/lv3m.wav audio/carol.wav; do
  [ -s "$src/$f" ] || { echo "missing $src/$f (SRC=DIR sets the folder; mac-aligner-gpu.sh PART=build makes it)" >&2; exit 2; }
done
tar xzf "$TGZ" -C "$w"; cd "$w"; chmod +x kb-pin kb-new fa-pin fa-new
out="$w/result.txt"; : > "$out"; say() { echo "$*" | tee -a "$out"; }
say "$(date -u +%FT%TZ) load:$(uptime | sed 's/.*averages*://')"
say "== the kernel: near = mm32_conv, pack = mm32_panels_packed (2 rounds, old kernel and new in turn)"
for r in 1 2; do for b in kb-pin kb-new; do ./$b | sed "s/^/$b $r: /" | tee -a "$out"; done; done
run() { # NAME BINARY PT CLIP: the --check line's words and ms, then the stages' totals in ms
  AIL_W2V_PT="$3" AIL_W2V_PROF=1 "$2" fa-serve "$src/model.safetensors" "$src/audio/$4.wav" --check "$4.ref.jsonl" > o.txt 2> e.txt || { say "$1 $4 FAILED: $(tail -1 e.txt)"; return 0; }
  line="$(cat o.txt e.txt | grep ' words: ' | tail -1)"
  stages="$(sed -nE 's/^ *(w2v [a-z+ ]*[a-z]).*: ([0-9]+) ms.*/\1|\2/p' e.txt | awk -F'|' '{t[$1]+=$2} END{for(k in t) printf "%s %d; ",k,t[k]}')"
  say "$1 $4: $line | $stages"
}
say "== the aligner, 3 rounds in turn"
for r in 1 2 3; do for c in lv3m carol; do
  if [ -n "${OLD:-}" ]; then run "$r old" "$OLD" "" "$c"; fi
  run "$r main" ./fa-pin 96 "$c"
  run "$r main-48" ./fa-pin 48 "$c"
  run "$r fix" ./fa-new 96 "$c"
  run "$r fix-48" ./fa-new 48 "$c"
done; done
say "$(date -u +%FT%TZ) load:$(uptime | sed 's/.*averages*://')"
echo "results: $out"
