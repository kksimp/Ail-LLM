#!/usr/bin/env bash
# The word aligner on the M2: Ail-LLM main (base) against the packed GPU products and the CPU path that keeps its buffers (new).
# Reads files, writes only its own work folder; no network.
#   TGZ=/path/mac-packed.tgz bash mac-packed.sh
#   booking: 4 cores, 1500 MB, 10 minutes, GPU YES, quiet YES
set -euo pipefail
SHA=10d87be3a93c6ff36f8f1faeef2161a0b7938c367513c13f7f4a2ee79aa6e390
src="${SRC:-$HOME/ail-train-work/aligner-mac}"; w="${WORK:-$HOME/ail-train-work/aligner-packed}"; mkdir -p "$w"
sha() { if command -v shasum >/dev/null; then shasum -a 256 "$1"; else sha256sum "$1"; fi | cut -d' ' -f1; }
[ "$(sha "$TGZ")" = "$SHA" ] || { echo "the archive has another sha256 than expected" >&2; exit 2; }
for f in model.safetensors audio/lv3m.wav audio/carol.wav; do
  [ -s "$src/$f" ] || { echo "missing $src/$f (SRC=DIR sets the folder)" >&2; exit 2; }
done
tar xzf "$TGZ" -C "$w"; cd "$w"; chmod +x fa-base fa-new
out="$w/result.txt"; : > "$out"; say() { echo "$*" | tee -a "$out"; }
tm=(/usr/bin/time -l); [ "$(uname)" = Darwin ] || tm=(/usr/bin/time -v)
say "$(date -u +%FT%TZ) load:$(uptime | sed 's/.*averages*://')"
run() { # NAME BINARY KNOBS CLIP ARGS: ms of the windows, peak memory, and how many words' times differ from base --gpu's (or the CPU base's)
  AIL_W2V_GPU="$3" AIL_W2V_PROF="${PROF:-}" "${tm[@]}" "$2" fa-serve "$src/model.safetensors" "$src/audio/$4.wav" --check "$4.ref.jsonl" ${5:-} > o.txt 2> e.txt || { say "$1 $4 FAILED: $(tail -3 e.txt | tr '\n' ' ')"; return 0; }
  if grep -q "on the CPU\|plain kernels" e.txt; then say "$1 $4: NOT on the kernels asked for: $(grep "on the CPU\|plain kernels" e.txt | head -1)"; fi
  cat o.txt e.txt | grep "^window" | grep -v ctc | sort > "t.txt" || true
  key="ref-$4${5:-}.txt"; [ -e "$key" ] || cp t.txt "$key"
  moved=$(diff "$key" t.txt | grep -c '^[<>]' || true)
  ms=$(cat o.txt e.txt | grep ' words: ' | tail -1 | sed 's/.*; //')
  mem=$(awk '/maximum resident/{print int($1/1048576)" MB"} /Maximum resident/{print int($6/1024)" MB"} /peak memory footprint/{print "footprint "int($1/1048576)" MB"}' e.txt | tr '\n' ' ')
  say "$1 $4: $ms; $mem; lines of word times unlike base: $moved"
}
rm -f ref-*.txt
for c in lv3m carol; do run "warm base" ./fa-base "" $c --gpu; run "warm new" ./fa-new "" $c --gpu; run "warm pos16" ./fa-new pos16 $c --gpu; run "warm nopack" ./fa-new nopack $c --gpu; done
say "== GPU, 5 rounds in turn (pos16: smaller groups in the positional convolution; nopack: only the first convolution's change)"
for r in 1 2 3 4 5; do for c in lv3m carol; do
  run "$r base" ./fa-base "" $c --gpu; run "$r new" ./fa-new "" $c --gpu
  run "$r pos16" ./fa-new pos16 $c --gpu; run "$r nopack" ./fa-new nopack $c --gpu
done; done
say "== where the GPU's time goes, each job alone, carol, ms"
for v in "base:./fa-base:" "new:./fa-new:" "pos16:./fa-new:pos16" "nopack:./fa-new:nopack"; do
  IFS=: read -r n b k <<< "$v"
  AIL_W2V_GPU="$k" AIL_W2V_PROF=gpu "$b" fa-serve "$src/model.safetensors" "$src/audio/carol.wav" --check carol.ref.jsonl --gpu > /dev/null 2> e.txt || true
  say "$n: $(grep 'frames, ms:' e.txt | sed 's/.*ms: //' | tr ',' '\n' | sed 's/^ *//' | awk '{v=$NF; $NF=""; t[$0]+=v} END{for(k in t) printf "%s%d; ",k,t[k]}')"
done
say "== CPU, 5 rounds in turn"
for r in 1 2 3 4 5; do for c in lv3m carol; do run "$r cpu-base" ./fa-base "" $c; run "$r cpu-new" ./fa-new "" $c; done; done
say "$(date -u +%FT%TZ) load:$(uptime | sed 's/.*averages*://')"
echo "results: $out"
