#!/usr/bin/env bash
# Merge check for Ail-LLM PRs 545 and 531 on ail-linux (lane moe-cpu; 4 cores, 8 GB, x86-64 with AVX2), in short parts
# that can run in separate bookings with any gap between them. Run them in this order:
#   PART=fetch        the model and audio (about 400 MB)
#   PART=main         build main e73ea7e (AIL 7197243d)
#   PART=pin          build PR 545, 05e2fda (main on landed AIL e2f012db, whose std.audio.conv sums in another order)
#   PART=words-pin    word times of main and 545 against each other and the saved torchaudio reference: decides 545
#   PART=pr531        build 531, b30b758 (main c30f96b merged in, so 545 too)
#   PART=words-pr531  word times of 531 against main and torchaudio
#   PART=tests        ail test on 531
#   PART=parcheck     ./run.sh parcheck on 531 (one more full build)
#   PART=speed        timings of the three builds, t4, 3 rounds
#   PART=verdict      one line for each PR; exit 0 only when every part has passed
# A part that is cut off counts as not finished: run it again. A finished build or download is kept. The builds of main
# and 545 are taken from the pin gate's folder (GATE, default ~/ail-llm-pin-e2f0) when it has them for the same commits.
# A word-time part fails on any word time that is not main's and torch's. Speed and ctc are reported, not judged.
# Everything goes in ~/music-aligner, checked by sha256: the model (huggingface.co), two public-domain LibriVox
# recordings (archive.org MP3s, cut to 16 kHz WAV here), and ffmpeg from a PyPI wheel (used from the folder, not
# installed) when the machine has none. Needs git, curl, python3, about 6 GB of disk. No installs, no sudo.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
PART="${PART:-}"
case "$PART" in fetch|main|pin|words-pin|pr531|words-pr531|tests|parcheck|speed|verdict) ;;
  *) echo "PART=fetch|main|pin|words-pin|pr531|words-pr531|tests|parcheck|speed|verdict bash run.sh" >&2; exit 2 ;; esac
w="$HOME/music-aligner"; log="$w/repin-logs"; state="$w/repin-state"; mkdir -p "$w/audio" "$log" "$state"; cd "$w"
main=e73ea7edaa060879114e58fe4e63e0f085f939fd
pin=05e2fdaf348ab395132a6c6eb50e592a76fcba33
pr531=b30b758aff7c041fd612a04bc73aefd6b83d4d46
GATE="${GATE:-$HOME/ail-llm-pin-e2f0}"; T=4
out="$w/result-repin-$(hostname).md"
for x in git curl python3 sha256sum flock; do command -v "$x" >/dev/null || { echo "$x is missing" >&2; exit 2; }; done
grep -qw avx2 /proc/cpuinfo || { echo "this CPU shows no AVX2" >&2; exit 2; }
exec 9> "$w/.repin-lock"; flock -n 9 || { echo "another part is running in $w" >&2; exit 2; }
say() { echo "$*" | tee -a "$out"; }
ok() { [ "$(cat "$state/$1" 2>/dev/null)" = ok ]; }
need() { local p; for p in "$@"; do ok "$p" || { say "- PART=$p has not passed; run it first"; fin FAILED; }; done; }
fin() { # ok|FAILED: records the part's result and ends
  echo "$1" > "$state/$PART"; say "= $PART $1, $SECONDS s"; cp "$out" "$here/" 2>/dev/null || true
  [ "$1" = ok ] && exit 0; exit 1
}
if [ "$PART" = verdict ]; then
  say ""; all=0
  check() { # PR PART...
    local pr="$1" p v bad=; shift
    for p in "$@"; do v="$(cat "$state/$p" 2>/dev/null || echo "not run")"; [ "$v" = ok ] || bad="$bad $p ($v)"; done
    if [ -z "$bad" ]; then say "VERDICT $pr: PASS"; else say "VERDICT $pr: FAIL:$bad"; all=1; fi
  }
  check 545 fetch main pin words-pin
  check 531 fetch main pin pr531 words-pr531 tests parcheck speed
  cp "$out" "$here/" 2>/dev/null || true
  exit $all
fi
echo "not finished" > "$state/$PART"
say ""; say "# $PART, $(hostname), $(date -u +%FT%RZ), $(lscpu | sed -n 's/^Model name: *//p'), $(nproc) threads, $(awk '/MemTotal/{m=$2} /MemAvailable/{a=$2} END{printf "%d MB, %d MB free", m/1024, a/1024}' /proc/meminfo), load $(cut -d' ' -f1-3 /proc/loadavg)"
wavof() { if [ "$1" = carol ]; then echo audio/carol-deck.wav; else echo audio/lv3m.wav; fi; }
bin() { echo "$w/ail-llm-rp-${1:0:12}"; }

if [ "$PART" = fetch ]; then
trap 'say "- a download or conversion failed"; fin FAILED' ERR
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
get model.safetensors 8aa76ab2243c81747a1f832954586bc566090c83a0ac167df6f31f0fa917d74a https://huggingface.co/facebook/wav2vec2-base-960h/resolve/22aad52d435eb6dbaf354bdad9b0da84ce7d6156/model.safetensors
get audio/lv.mp3 9d65f34e7cac8d22951136949f347a59fb7f198657bb09305f46e40f13f55458 https://archive.org/download/count_monte_cristo_0711_librivox/count_of_monte_cristo_001_dumas_64kb.mp3
get audio/deck.mp3 5a43c89e5d25597d4a116b7d88671398117bc56299d55a23aaa21162176ab31c https://archive.org/download/christmascarols_2015_1512_librivox/ccc15_20_deckthehall_64kb.mp3
wav audio/lv3m.wav audio/lv.mp3 485be2f1c2bca9877bc178eca714657400c69f83cdc9e281a9b7ba4500119041 -t 180
wav audio/carol-deck.wav audio/deck.mp3 e43e49cd7361490014af32fe41a817b41a9f40fd609eda5aaeb69670ac715aaf
if [ -n "$notes" ]; then say "- NOTE:$notes"; fi
say "- model and audio ready"; fin ok
fi

on() { # COMMIT: the checkout at it
  [ -d Ail-LLM/.git ] || { rm -rf Ail-LLM.part; git clone -q https://github.com/kksimp/Ail-LLM.git Ail-LLM.part && mv Ail-LLM.part Ail-LLM; }
  git -C Ail-LLM cat-file -e "$1^{commit}" 2>/dev/null || git -C Ail-LLM fetch -q origin claude/w2v-singles
  [ "$(git -C Ail-LLM rev-parse HEAD)" = "$1" ] || git -C Ail-LLM checkout -q -f --detach "$1"
}
case "$PART" in main|pin|pr531)
  c="${!PART}"; b="$(bin "$c")"
  if [ -x "$b" ]; then say "- $PART $c: kept from an earlier run"; fin ok; fi
  # What was measured with an older binary of this name no longer counts.
  case "$PART" in main) stale="words-pin words-pr531";; pin) stale=words-pin;; pr531) stale="words-pr531 tests parcheck";; esac
  for p in $stale speed; do rm -f "$state/$p"; done
  if [ "$PART" != pr531 ] && [ "$(cat "$GATE/built-$PART" 2>/dev/null)" = "$c" ] && [ -x "$GATE/$PART/build/ail-llm" ]; then
    cp "$GATE/$PART/build/ail-llm" "$b.part" && mv "$b.part" "$b"; say "- $PART $c: the pin gate's build ($GATE)"; fin ok
  fi
  [ "$(df -Pk "$w" | awk 'NR==2{print $4}')" -gt 6000000 ] || { say "- under 6 GB free in $w"; fin FAILED; }
  on "$c" || { say "- cannot check out $c"; fin FAILED; }
  # 531 has 545's AIL pin: start from the pin gate's compiler when this folder has none.
  if [ "$PART" = pr531 ] && [ ! -d Ail-LLM/.ail-src ] && [ -d "$GATE/pin/.ail-src/.git" ]; then
    rm -rf ail-src.part; cp -a "$GATE/pin/.ail-src" ail-src.part && mv ail-src.part Ail-LLM/.ail-src
  fi
  rm -rf Ail-LLM/build/ail-llm Ail-LLM/build/guide-lite
  if (cd Ail-LLM && ./run.sh build) > "$log/build-$PART.log" 2>&1 && cp Ail-LLM/build/ail-llm "$b.part" && mv "$b.part" "$b"; then
    say "- build $PART $c: ok"; fin ok
  fi
  say "- build $PART $c: FAILED (out of memory if the log ends in 'Killed')"; tail -20 "$log/build-$PART.log" | tee -a "$out"; fin FAILED ;;
esac

if [ "$PART" = words-pin ] || [ "$PART" = words-pr531 ]; then
  x="${PART#words-}"; need fetch main "$x"
  st=ok
  for f in lv3m carol; do for v in main "$x"; do
    js="$log/$f-$v.json"
    # Each line of the reference is a request too (ws, we, words); the answers are the word times.
    if ! AIL_THREADS=$T "$(bin "${!v}")" fa-serve model.safetensors "$(wavof $f)" < "$here/$f.ref.jsonl" > "$js" 2> "$log/$f-$v.err"; then
      say "- $f $v: fa-serve FAILED"; tail -3 "$log/$f-$v.err" | tee -a "$out"; : > "$js"; st=FAILED
    fi
    r=0; text="$(python3 -I "$here/cmp.py" "$here/$f.ref.jsonl" "$log/$f-main.json" "$js" 2>&1)" || r=$?
    say "- $f $v: $text"
    if [ "$v" = "$x" ] && [ "$r" -ne 0 ]; then st=FAILED; fi
  done; done
  fin $st
fi

if [ "$PART" = tests ] || [ "$PART" = parcheck ]; then
  need pr531; on "$pr531" || { say "- cannot check out $pr531"; fin FAILED; }
  # The compiler checkout must be the pin's; build again if another build moved it.
  if [ ! -d Ail-LLM/build/guide-lite ] || [ "$(git -C Ail-LLM/.ail-src rev-parse HEAD 2>/dev/null)" != "$(cat Ail-LLM/.ail-version)" ]; then
    (cd Ail-LLM && ./run.sh build) > "$log/build-again.log" 2>&1 || { say "- the build failed"; tail -20 "$log/build-again.log" | tee -a "$out"; fin FAILED; }
  fi
  st=ok
  if [ "$PART" = tests ]; then (cd Ail-LLM && env -u AIL_ACCEL ./.ail-src/ail test src/main.ail) > "$log/$PART.log" 2>&1 || st=FAILED
  else (cd Ail-LLM && ./run.sh parcheck) > "$log/$PART.log" 2>&1 || st=FAILED; fi
  if [ $st = ok ]; then say "- $(tail -1 "$log/$PART.log")"; else tail -20 "$log/$PART.log" | tee -a "$out"; fi
  fin $st
fi

# speed
need fetch main pin pr531
stage() { awk -F': ' '/conv 1 run|w2v convs|w2v layers/{k=$1; gsub(/\([0-9]+ frames\)|\(attention [0-9]+ ms\)/,"",k); gsub(/ +$/,"",k); gsub(/^ +/,"",k); v=$2; sub(/ ms/,"",v); s[k]+=v} END{for(k in s) printf "%s %s; ", k, s[k]}' "$log/run.err"; }
st=ok
for f in lv3m carol; do
  say "## $f, t$T (load $(cut -d' ' -f1-3 /proc/loadavg))"
  for rep in 1 2 3; do for v in main pin pr531; do
    r=0; s=$(date +%s%N)
    AIL_W2V_PROF=1 AIL_THREADS=$T "$(bin "${!v}")" fa-serve model.safetensors "$(wavof $f)" --check "$here/$f.ref.jsonl" > "$log/run.out" 2> "$log/run.err" || r=$?
    ms=$(( ($(date +%s%N) - s) / 1000000 )); [ $r -eq 0 ] || st=FAILED
    say "- $v r$rep: wall $ms ms (exit $r) | $(tail -1 "$log/run.out" | sed 's/^[^:]*: //') | $(stage)"
  done; done
done
fin $st
