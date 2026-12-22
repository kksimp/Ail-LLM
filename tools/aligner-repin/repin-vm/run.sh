#!/usr/bin/env bash
# Merge check for Ail-LLM PRs 545 and 531 on ail-linux (lane moe-cpu; 4 cores, 8 GB, x86-64 with AVX2). Three builds:
#   main  = e73ea7e (AIL 7197243d),
#   pin   = 05e2fda (PR 545: main on landed AIL e2f012db, whose std.audio.conv sums in another order),
#   pr531 = 5f0cabe (531 with 545 merged in).
# Order: builds one at a time, word times (fa-serve's JSON at t4 against main and the saved torchaudio reference),
# the word-time verdicts, pr531's ail test and parcheck, timings (t4, 3 rounds), final verdicts.
# A verdict fails on any word time that is not main's and torch's. Speed and ctc are reported, not judged.
# Everything goes in ~/music-aligner, checked by sha256: the model (378 MB, huggingface.co), two public-domain LibriVox
# recordings (archive.org MP3s, cut to 16 kHz WAV here), and ffmpeg from a PyPI wheel (used from the folder, not
# installed) when the machine has none. Needs git, curl, python3 and about 8 GB of disk. No installs, no sudo.
# Run again after an interruption: finished builds and downloads are kept.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
w="$HOME/music-aligner"; mkdir -p "$w/audio" "$w/repin-logs"; cd "$w"
main=e73ea7edaa060879114e58fe4e63e0f085f939fd
pin=05e2fdaf348ab395132a6c6eb50e592a76fcba33
pr531=5f0cabe19f3cda2d50f2305966b3122298aa6e88
log="$w/repin-logs"; T=4
for x in git curl python3 sha256sum; do command -v "$x" >/dev/null || { echo "$x is missing" >&2; exit 2; }; done
grep -qw avx2 /proc/cpuinfo || { echo "this CPU shows no AVX2" >&2; exit 2; }
free_kb=$(df -Pk "$w" | awk 'NR==2{print $4}')
[ "$free_kb" -gt 8000000 ] || { echo "only $((free_kb / 1024)) MB free in $w; this needs about 8 GB" >&2; exit 2; }

is() { [ -s "$1" ] && echo "$2  $1" | sha256sum -c --status; }
get() { # FILE SHA256 URL
  is "$1" "$2" && return 0
  curl -sSfL --retry 3 -o "$1.part" "$3" && mv "$1.part" "$1"
  is "$1" "$2" || { echo "$1 from $3 has another sha256" >&2; exit 2; }
}
ff=
ffmpeg_bin() {
  if command -v ffmpeg >/dev/null; then ff=ffmpeg; return; fi
  get ffmpeg.whl 4749aa8d7c46c0c194373e97d0dba0b8cee66cd1c4fcea84a91ac37d46f79dc1 https://files.pythonhosted.org/packages/5d/14/3b70aad546d18016d41ab45f41046ea0ab857a9b353fdf12f3f07a7a6f15/imageio_ffmpeg-0.8.2-py3-none-manylinux_2_28_x86_64.whl
  mkdir -p ffmpeg-wheel && python3 -I -m zipfile -e ffmpeg.whl ffmpeg-wheel
  ff="$w/ffmpeg-wheel/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2"; chmod +x "$ff"
}
pcm() { python3 -I -c 'import hashlib,sys,wave; print(hashlib.sha256(wave.open(sys.argv[1]).readframes(10**9)).hexdigest())' "$1" 2>/dev/null || true; }
wav() { # OUT.wav MP3 SAMPLES_SHA256 [ffmpeg input options]
  local o="$1" m="$2" h="$3"; shift 3
  [ "$(pcm "$o")" = "$h" ] && return 0
  ffmpeg_bin
  "$ff" -loglevel error -y -i "$m" "$@" -ar 16000 -ac 1 -c:a pcm_s16le "$o"
  # The reference was made on these exact samples; another decoder may differ in the last bit, so say so and go on.
  [ "$(pcm "$o")" = "$h" ] || notes="$notes $(basename "$o") samples differ from the reference's audio;"
}
notes=
echo "fetching model and audio" >&2
get model.safetensors 8aa76ab2243c81747a1f832954586bc566090c83a0ac167df6f31f0fa917d74a https://huggingface.co/facebook/wav2vec2-base-960h/resolve/22aad52d435eb6dbaf354bdad9b0da84ce7d6156/model.safetensors
get audio/lv.mp3 9d65f34e7cac8d22951136949f347a59fb7f198657bb09305f46e40f13f55458 https://archive.org/download/count_monte_cristo_0711_librivox/count_of_monte_cristo_001_dumas_64kb.mp3
get audio/deck.mp3 5a43c89e5d25597d4a116b7d88671398117bc56299d55a23aaa21162176ab31c https://archive.org/download/christmascarols_2015_1512_librivox/ccc15_20_deckthehall_64kb.mp3
wav audio/lv3m.wav audio/lv.mp3 485be2f1c2bca9877bc178eca714657400c69f83cdc9e281a9b7ba4500119041 -t 180
wav audio/carol-deck.wav audio/deck.mp3 e43e49cd7361490014af32fe41a817b41a9f40fd609eda5aaeb69670ac715aaf
wavof() { if [ "$1" = carol ]; then echo audio/carol-deck.wav; else echo audio/lv3m.wav; fi; }

out="$w/result-repin-$(hostname)-$(date -u +%Y-%m-%dT%H%MZ).md"
bad_pin=; bad_pr531=
say() { echo "$*" | tee -a "$out"; }
verdicts() { # LABEL
  if [ -z "$bad_pin" ]; then say "$1 545: PASS"; else say "$1 545: FAIL ($bad_pin )"; fi
  if [ -z "$bad_pr531" ]; then say "$1 531: PASS"; else say "$1 531: FAIL ($bad_pr531 )"; fi
}
finish() {
  say ""; verdicts VERDICT
  cp "$out" "$here/" 2>/dev/null || true
  echo "result: $out; logs and word JSON: $log" >&2
  [ -z "$bad_pin$bad_pr531" ] || exit 1
}
: > "$out"
say "# PRs 545 and 531 against main, $(hostname), $(date -u)"
say "CPU: $(lscpu | sed -n 's/^Model name: *//p'), $(nproc) threads, $(awk '/MemTotal/{m=$2} /MemAvailable/{a=$2} END{printf "%d MB, %d MB free", m/1024, a/1024}' /proc/meminfo); load $(cut -d' ' -f1-3 /proc/loadavg)"
say "main $main, pin (545) $pin, pr531 $pr531${notes:+; NOTE:$notes}"
say ""
[ -d Ail-LLM ] || git clone -q https://github.com/kksimp/Ail-LLM.git
git -C Ail-LLM fetch -q origin claude/w2v-singles
on() { [ "$(git -C Ail-LLM rev-parse HEAD)" = "$1" ] || git -C Ail-LLM checkout -q -f --detach "$1"; }
bin() { echo "$w/ail-llm-rp-${1:0:12}"; }
build() {
  if [ -x "$(bin "$2")" ]; then say "- build $1: kept from an earlier run"; return; fi
  local s=$SECONDS; echo "building $1" >&2
  on "$2"
  rm -rf Ail-LLM/build/ail-llm Ail-LLM/build/guide-lite
  if (cd Ail-LLM && ./run.sh build) > "$log/build-$1.log" 2>&1 && cp Ail-LLM/build/ail-llm "$(bin "$2").part" && mv "$(bin "$2").part" "$(bin "$2")"; then
    say "- build $1: ok, $((SECONDS - s)) s"
  else
    say "- build $1: FAILED after $((SECONDS - s)) s (out of memory if the log ends in 'Killed')"; tail -20 "$log/build-$1.log" | tee -a "$out"
    bad_pin="$bad_pin build-$1"; bad_pr531="$bad_pr531 build-$1"; finish; exit 1
  fi
}
build main "$main"
build pin "$pin"
build pr531 "$pr531"

say ""; say "## word times, t$T"
for f in lv3m carol; do for v in main pin pr531; do
  js="$log/$f-$v.json"
  # Each line of the reference is a request too (ws, we, words); the answers are the word times.
  if ! AIL_THREADS=$T "$(bin "${!v}")" fa-serve model.safetensors "$(wavof $f)" < "$here/$f.ref.jsonl" > "$js" 2> "$log/$f-$v.err"; then
    say "- $f $v: fa-serve FAILED"; tail -3 "$log/$f-$v.err" | tee -a "$out"; : > "$js"
  fi
  st=0; text="$(python3 -I "$here/cmp.py" "$here/$f.ref.jsonl" "$log/$f-main.json" "$js" 2>&1)" || st=$?
  say "- $f $v: $text"
  if [ "$st" -ne 0 ]; then case "$v" in pin) bad_pin="$bad_pin words-$f";; pr531) bad_pr531="$bad_pr531 words-$f";; esac; fi
done; done
verdicts "WORD TIMES"

say ""; say "## tests, pr531"
on "$pr531"
# The AIL checkout follows the pin (run.sh's build does that; an earlier run may have left another one).
(cd Ail-LLM && ./run.sh build) > "$log/build-test.log" 2>&1 || true
if (cd Ail-LLM && env -u AIL_ACCEL ./.ail-src/ail test src/main.ail) > "$log/test.log" 2>&1; then
  say "- ail test src/main.ail: ok, $(tail -1 "$log/test.log")"
else
  say "- ail test src/main.ail: FAILED"; tail -20 "$log/test.log" | tee -a "$out"; bad_pr531="$bad_pr531 tests"
fi
if (cd Ail-LLM && ./run.sh parcheck) > "$log/parcheck.log" 2>&1; then
  say "- parcheck: ok"
else
  say "- parcheck: FAILED"; tail -20 "$log/parcheck.log" | tee -a "$out"; bad_pr531="$bad_pr531 parcheck"
fi

stage() { awk -F': ' '/conv 1 run|w2v convs|w2v layers/{k=$1; gsub(/\([0-9]+ frames\)|\(attention [0-9]+ ms\)/,"",k); gsub(/ +$/,"",k); gsub(/^ +/,"",k); v=$2; sub(/ ms/,"",v); s[k]+=v} END{for(k in s) printf "%s %s; ", k, s[k]}' "$log/run.err"; }
for f in lv3m carol; do
  say ""; say "## speed, $f, t$T (load $(cut -d' ' -f1-3 /proc/loadavg))"
  for rep in 1 2 3; do for v in main pin pr531; do
    st=0; s=$(date +%s%N)
    AIL_W2V_PROF=1 AIL_THREADS=$T "$(bin "${!v}")" fa-serve model.safetensors "$(wavof $f)" --check "$here/$f.ref.jsonl" > "$log/run.out" 2> "$log/run.err" || st=$?
    ms=$(( ($(date +%s%N) - s) / 1000000 ))
    say "- $v r$rep: wall $ms ms (exit $st) | $(tail -1 "$log/run.out" | sed 's/^[^:]*: //') | $(stage)"
  done; done
done
finish
