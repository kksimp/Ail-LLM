#!/usr/bin/env bash
# Lane whisper-enc: the half-precision form of `whisper --gpu` (AIL PRs 2899 and 2900), checked and timed: the branch of
# Ail-LLM PR 547 plus the patch at the end of this file. The software Vulkan device has no SIMD groups of 32 lanes, so
# on Linux the check runs the single-precision form (unchanged numbers) and only the Mac runs the new products.
# One script for two machines:
#   Linux (ail-linux, under a VM lease): bash whisper-gpu.sh
#       build, tests, parcheck, downloads, then one window on a software Vulkan device against our own CPU encoder. No
#       timings. In slots: PART=build, then PART=tests, PART=parcheck, PART=fetch, PART=check, one a run, in that order.
#   macOS, two bookings: BUILD_ONLY=1 bash whisper-gpu.sh    (the build; not quiet)
#                        BIN=/path/ail-llm SKIP_BUILD=1 bash ...    (a cross-built binary; no build booking needed)
#                        SKIP_BUILD=1 bash whisper-gpu.sh    (GPU, quiet: words against our CPU path, times against mlx-whisper)
# The bar: the same words and the same word times as our CPU path. The last line of the result says PASS or FAIL.
# Deletes nothing. Text output only; the result file's path is printed at the end.
set -uo pipefail
BRANCH="${BRANCH:-claude/project-thread-vwowmo}"
WORK="${WORK:-$HOME/ail-train-work/whisper-f16}"
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
mkdir -p "$WORK"; cd "$WORK" || exit 1
PART="${PART:-all}"
case "$PART" in all|build|tests|parcheck|fetch|check) ;; *) echo "FAIL: PART=$PART is not a part"; exit 2 ;; esac
want() { [ "$PART" = all ] || [ "$PART" = "$1" ]; }
[ "$PART" = build ] && BUILD_ONLY=1
[ "$PART" = all ] || [ "$PART" = build ] || SKIP_BUILD=1
OS="$(uname -s)"
STAMP="$(date -u +%Y%m%dT%H%MZ)"
RES="$WORK/results-$STAMP"; mkdir -p "$RES"
OUT="$RES/result.md"; : > "$OUT"
put() { echo "$*" | tee -a "$OUT"; }
die() { put "FAIL: $*"; echo "result: $OUT"; exit 1; }

free_gb() { df -Pk "$WORK" | awk 'NR==2{print int($4/1048576)}'; }
[ "$(free_gb)" -ge 12 ] || die "only $(free_gb) GB of disk free, 12 needed"
if [ "$OS" = Darwin ] && pgrep -x Discord >/dev/null; then die "Discord is open: no heavy work now, run this later"; fi

# Runs a command with a memory limit (MB) and a time limit (s) on that process alone; peak in PEAK.
PEAK=0
guarded() { # LIMIT_MB LIMIT_S command...
  local mb="$1" s="$2" t0=$SECONDS r pid
  shift 2
  "$@" & pid=$!
  PEAK=0
  while kill -0 "$pid" 2>/dev/null; do
    r=$(ps -o rss= -p "$pid" 2>/dev/null | awk '{print int($1/1024)}'); r="${r:-0}"
    [ "$r" -gt "$PEAK" ] && PEAK=$r
    if [ "$r" -gt "$mb" ] || [ $((SECONDS - t0)) -gt "$s" ]; then
      kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
      put "  stopped: $r MB after $((SECONDS - t0)) s (limits $mb MB, $s s)"; return 137
    fi
    sleep 1
  done
  wait "$pid"
}

# ---- build ----
if [ -z "${SKIP_BUILD:-}" ]; then
  [ -d Ail-LLM/.git ] || git clone -q https://github.com/kksimp/Ail-LLM || die "clone"
  git -C Ail-LLM fetch -q origin "$BRANCH" && git -C Ail-LLM checkout -q -f --detach FETCH_HEAD || die "fetch $BRANCH"
  sed '1,/^__PATCH__$/d' "$SELF" > "$RES/f16.patch"
  git -C Ail-LLM apply --index --3way "$RES/f16.patch" || die "the patch does not apply to $BRANCH"
  echo "building $(git -C Ail-LLM rev-parse --short HEAD)" >&2
  (cd Ail-LLM && ./run.sh build) > "$RES/build.log" 2>&1 || { tail -40 "$RES/build.log" | tee -a "$OUT"; die "the build"; }
fi
BIN="${BIN:-$WORK/Ail-LLM/build/ail-llm}"
[ -x "$BIN" ] || die "no build at $BIN"
put "# whisper --gpu, $(uname -sm), $(date -u +%Y-%m-%dT%H:%MZ)"
put "binary $BIN, sha256 $( (sha256sum "$BIN" 2>/dev/null || shasum -a 256 "$BIN") | cut -c1-12)"
[ -d Ail-LLM ] && put "Ail-LLM $(git -C Ail-LLM rev-parse --short=10 HEAD) + the f16 patch, AIL $(cut -c1-9 Ail-LLM/.ail-version), $(free_gb) GB of disk free"
if [ -n "${BUILD_ONLY:-}" ]; then put "PASS (build)"; echo "result: $OUT"; exit 0; fi

# Words and times of two JSON results: identical, or how they differ. Exit 0 when identical.
cat > "$RES/cmp.py" <<'PY'
import difflib, json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
def words(d): return [(w[0].strip(), w[1], w[2], w[3]) for s in d["segments"] for w in s["words"]]
wa, wb = words(a), words(b)
m = difflib.SequenceMatcher(a=[w[0] for w in wa], b=[w[0] for w in wb], autojunk=False).get_matching_blocks()
pairs = [(wa[x.a + k], wb[x.b + k]) for x in m for k in range(x.size)]
dt = [max(abs(p[1] - q[1]), abs(p[2] - q[2])) for p, q in pairs]
pr = [abs(p[3] - q[3]) for p, q in pairs]
same = len(wa) == len(wb) == len(pairs) and len(wa) > 0
ident = same and all(d < 1e-6 for d in dt)
print(f"  {sys.argv[3]}: words {len(wa)} and {len(wb)}, {len(pairs)} the same; times equal {sum(d < 1e-6 for d in dt)}/{len(dt)}, "
      f"largest difference {max(dt, default=0):.2f} s; probability {max(pr, default=0):.1e}{' [same words and times]' if ident else ''}")
sys.exit(0 if ident else 1)
PY
WARGS=(--words --json --hallucination-silence 2.0)

# ---- Linux: the software Vulkan check ----
if [ "$OS" = Linux ]; then
  if want tests; then
    (cd Ail-LLM && AIL_FIX=0 .ail-src/ail test src/main.ail) > "$RES/test.log" 2>&1; rc=$?
    put "- ail test src/main.ail: exit $rc, $(grep -E 'passed|failed' "$RES/test.log" | tail -1)"
    [ $rc = 0 ] || { tail -20 "$RES/test.log" | tee -a "$OUT"; die "tests (log $RES/test.log)"; }
  fi
  if want parcheck; then
    (cd Ail-LLM && ./run.sh parcheck) > "$RES/parcheck.log" 2>&1; rc=$?
    put "- parcheck: exit $rc, $(tail -1 "$RES/parcheck.log")"
    [ $rc = 0 ] || die "parcheck (log $RES/parcheck.log)"
  fi
  if [ "$PART" = tests ] || [ "$PART" = parcheck ]; then put "PASS ($PART)"; echo "result: $OUT"; exit 0; fi
  M="${MODEL:-$HOME/models/whisper-large-v3-turbo-mlx}"; mkdir -p "$M"
  get() { [ -s "$2" ] || { curl -fsSL --retry 4 -o "$2.part" "$1" && mv "$2.part" "$2"; } || die "download $1"; }
  get https://huggingface.co/mlx-community/whisper-large-v3-turbo/resolve/main/config.json "$M/config.json"
  get https://huggingface.co/mlx-community/whisper-large-v3-turbo/resolve/main/weights.safetensors "$M/weights.safetensors"
  get https://raw.githubusercontent.com/openai/whisper/main/whisper/assets/multilingual.tiktoken "$M/multilingual.tiktoken"
  get https://github.com/ggml-org/whisper.cpp/raw/master/samples/jfk.wav "$WORK/jfk.wav"
  # Mesa's software Vulkan: the installed one, else its packages unpacked into WORK (no root, nothing installed).
  icd="$(ls /usr/share/vulkan/icd.d/lvp_icd*.json 2>/dev/null | head -1)"
  if [ -z "$icd" ] || ! ldconfig -p | grep -q 'libvulkan\.so\.1'; then
    V="$WORK/lavapipe"; mkdir -p "$V/deb" "$V/root"
    if [ ! -e "$V/ok" ]; then
      pk="$(apt-get -s install --no-install-recommends mesa-vulkan-drivers libvulkan1 2>/dev/null | awk '/^Inst/{print $2}')"
      [ -n "$pk" ] || die "apt names no Vulkan packages"
      # shellcheck disable=SC2086
      (cd "$V/deb" && apt-get download $pk) > "$RES/apt.log" 2>&1 || die "apt-get download (log $RES/apt.log)"
      for d in "$V"/deb/*.deb; do dpkg -x "$d" "$V/root" || die "unpack $d"; done
      touch "$V/ok"
    fi
    L="$V/root/usr/lib/x86_64-linux-gnu"
    export LD_LIBRARY_PATH="$L${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    icd="$V/lvp.json"
    printf '{"file_format_version":"1.0.0","ICD":{"library_path":"%s/libvulkan_lvp.so","api_version":"1.3.0"}}\n' "$L" > "$icd"
  fi
  if [ "$PART" = fetch ]; then put "PASS (fetch): model $M, Vulkan $icd"; echo "result: $OUT"; exit 0; fi
  export AIL_GPU=vulkan VK_ICD_FILENAMES="$icd" VK_DRIVER_FILES="$icd"
  A=("$BIN" whisper "$M" "$WORK/jfk.wav" --vocab "$M/multilingual.tiktoken" "${WARGS[@]}")
  guarded 6500 600 "${A[@]}" > "$RES/cpu.json" 2> "$RES/cpu.err" || { tail -5 "$RES/cpu.err"; die "the CPU run"; }
  put "- CPU: peak $PEAK MB; $(grep '^whisper:' "$RES/cpu.err" | tail -1)"
  AIL_LLM_WHISPER_PROF=1 AIL_LLM_WHISPER_GPU_CHECK=1 guarded 7000 2000 "${A[@]}" --gpu > "$RES/gpu.json" 2> "$RES/gpu.err" \
    || { tail -10 "$RES/gpu.err" | tee -a "$OUT"; die "the --gpu run"; }
  put "- --gpu (software Vulkan, a check and no timing): peak $PEAK MB"
  grep -E 'whisper --gpu|on the CPU' "$RES/gpu.err" | sed 's/^/    /' | tee -a "$OUT"
  grep -q 'this window on the CPU' "$RES/gpu.err" && die "a window fell back to the CPU"
  grep -q 'whisper --gpu check' "$RES/gpu.err" || die "the GPU encoder did not run"
  python3 "$RES/cmp.py" "$RES/gpu.json" "$RES/cpu.json" "--gpu against our CPU path" | tee -a "$OUT"
  [ "${PIPESTATUS[0]}" = 0 ] || die "words or times differ from our CPU path"
  put "PASS ($PART)"; echo "result: $OUT"; exit 0
fi

# ---- macOS ----
music="$HOME/Documents/Projects/music"
[ -d "$music/engine" ] || music="/Volumes/MacApkDrive/MovedFromMac/Users/macintosh/Documents/Projects/music"
PY="$music/engine/.venv-llm/bin/python"
[ -x "$PY" ] || die "no engine .venv-llm python under $music/engine"
# The model on the internal disk: an earlier job's copy, else one copy.
M="$HOME/ail-train-work/whisper-mac/model"
if [ ! -s "$M/weights.safetensors" ] || [ ! -s "$M/config.json" ]; then
  src=""
  for d in "$music/engine/models"/*whisper* "$music/engine/models"/*/*whisper* \
           "$HOME/.cache/huggingface/hub"/models--mlx-community--whisper-large-v3-turbo/snapshots/*; do
    if [ -f "$d/weights.safetensors" ] && [ -f "$d/config.json" ]; then src="$d"; break; fi
  done
  [ -n "$src" ] || die "no MLX speech model found"
  [ "$(free_gb)" -ge 14 ] || die "under 14 GB free: not copying the model"
  mkdir -p "$M"; cp -L "$src/config.json" "$src/weights.safetensors" "$M/" || die "copying the model"
fi
TIK="$("$PY" -c 'import mlx_whisper, os; print(os.path.join(os.path.dirname(mlx_whisper.__file__), "assets", "multilingual.tiktoken"))')"
[ -s "$TIK" ] || die "no multilingual.tiktoken in mlx_whisper"
A="$WORK/audio"; mkdir -p "$A"
if [ ! -s "$A/speech.wav" ]; then
  say -o "$A/speech.aiff" "Ask not what your country can do for you. The lookout signalled the three master from Smyrna, Trieste and Naples. Go tell it on the mountain, over the hills and everywhere. Deck the halls with boughs of holly. Twelve drummers drumming, eleven pipers piping, ten lords a leaping." \
    && afconvert -f WAVE -d LEI16@16000 -c 1 "$A/speech.aiff" "$A/speech.wav" || die "making the speech clip"
fi
if [ ! -s "$A/song.wav" ]; then
  song="$(find "$music/engine/outputs" "$music/outputs" -name '*.wav' -size +2M 2>/dev/null | head -1)"
  if [ -n "$song" ] && afconvert -f WAVE -d LEI16@16000 -c 1 "$song" "$A/full.wav"; then
    "$PY" - "$A/full.wav" "$A/song.wav" <<'PY'
import sys, wave
r = wave.open(sys.argv[1]); o = wave.open(sys.argv[2], "wb"); o.setparams(r.getparams())
o.writeframes(r.readframes(min(r.getnframes(), 90 * r.getframerate()))); o.close()
PY
  fi
fi
clips="speech"; [ -s "$A/song.wav" ] && clips="speech song"
cat > "$RES/mlxw.py" <<'PY'
import json, sys, time
import mlx_whisper
t = time.time()
r = mlx_whisper.transcribe(sys.argv[2], path_or_hf_repo=sys.argv[1], language="en", word_timestamps=True,
                           no_speech_threshold=None, hallucination_silence_threshold=2.0)
dt = time.time() - t
json.dump({"text": r["text"], "segments": [{"words": [[x["word"], x["start"], x["end"], x["probability"]]
           for x in s.get("words", [])]} for s in r["segments"]]}, open(sys.argv[3], "w"))
print(f"mlx-whisper: transcribe {dt * 1000:.0f} ms", file=sys.stderr)
PY
put "$(sysctl -n machdep.cpu.brand_string), $(($(sysctl -n hw.memsize) / 1073741824)) GB; mlx-whisper $("$PY" -c 'import importlib.metadata as m; print(m.version("mlx-whisper"), "mlx", m.version("mlx"))')"
now() { "$PY" -c 'import time; print(int(time.time() * 1000))'; }
load() { sysctl -n vm.loadavg | awk '{print $2}'; }
# one LABEL NAME LIMIT_MB command...: stdout to NAME.json, stderr to NAME.err; one line with the wall time and peak memory.
one() {
  local lab="$1" nm="$2" mb="$3" t0 t1 l rc; shift 3
  l="$(load)"; t0="$(now)"
  /usr/bin/time -l "$@" > "$RES/$nm.json" 2> "$RES/$nm.err" & local pid=$!
  # The watchdog follows the program under `time`, by its parent, never by a command line.
  local r c st=$SECONDS
  while kill -0 "$pid" 2>/dev/null; do
    c="$(pgrep -P "$pid" | head -1)"
    r=0; [ -n "$c" ] && r=$(ps -o rss= -p "$c" 2>/dev/null | awk '{print int($1/1024)}'); r="${r:-0}"
    if [ "$r" -gt "$mb" ] || [ $((SECONDS - st)) -gt 1200 ]; then [ -n "$c" ] && kill -9 "$c"; put "  $lab: stopped at $r MB"; fi
    sleep 0.2
  done
  wait "$pid"; rc=$?
  t1="$(now)"
  put "- $lab: $((t1 - t0)) ms wall, peak footprint $(awk '/peak memory footprint/{print int($1/1048576)}' "$RES/$nm.err") MB, max RSS $(awk '/maximum resident/{print int($1/1048576)}' "$RES/$nm.err") MB, load before $l$([ "$rc" = 0 ] || echo ", exit $rc")"
  grep -E '^whisper|^mlx-whisper' "$RES/$nm.err" | sed 's/^/    /' | tee -a "$OUT"
  return "$rc"
}
bad=0
ours() { # LABEL NAME CLIP extra...
  local lab="$1" nm="$2" c="$3"; shift 3
  one "$lab" "$nm" 6500 "$BIN" whisper "$M" "$A/$c.wav" --vocab "$TIK" "${WARGS[@]}" "$@"
}
for c in $clips; do
  put ""; put "## $c, $("$PY" -c "import wave,sys; r=wave.open(sys.argv[1]); print(round(r.getnframes()/r.getframerate(),1))" "$A/$c.wav") s of audio"
  AIL_LLM_WHISPER_PROF=1 ours "ours, CPU" "$c-cpu" "$c" || bad=1
  for r in 1 2; do
    one "mlx-whisper, run $r" "$c-mlx-$r" 6500 "$PY" "$RES/mlxw.py" "$M" "$A/$c.wav" "$RES/$c.mlx.json" || bad=1
    AIL_LLM_WHISPER_PROF=1 ours "ours, --gpu, run $r" "$c-gpu-$r" "$c" --gpu || bad=1
    AIL_LLM_WHISPER_PROF=1 AIL_LLM_WHISPER_GPU_ATT=f32 ours "ours, --gpu with f32 attention, run $r" "$c-attf32-$r" "$c" --gpu || bad=1
  done
  grep -l 'this window on the CPU' "$RES/$c"-*.err >/dev/null 2>&1 && { put "  a window fell back to the CPU"; bad=1; }
  grep -q 'weights f16, attention flash' "$RES/$c-gpu-2.err" || { put "  the half-precision form did not run"; bad=1; }
  "$PY" "$RES/cmp.py" "$RES/$c-gpu-2.json" "$RES/$c-cpu.json" "--gpu against our CPU path" | tee -a "$OUT"
  [ "${PIPESTATUS[0]}" = 0 ] || bad=1
  "$PY" "$RES/cmp.py" "$RES/$c-attf32-2.json" "$RES/$c-cpu.json" "f32 attention against our CPU path (not in the verdict)" | tee -a "$OUT"
  "$PY" "$RES/cmp.py" "$RES/$c-gpu-2.json" "$RES/$c.mlx.json" "--gpu against mlx-whisper (not in the verdict)" | tee -a "$OUT"
done
put ""; put "## Encoder numbers against the CPU encoder (speech, untimed)"
for at in f32 flash; do
  AIL_LLM_WHISPER_GPU_ATT=$at AIL_LLM_WHISPER_GPU_CHECK=1 ours "check, $at attention" "check-$at" speech --gpu || bad=1
done
put ""; [ "$bad" = 0 ] && put "PASS" || put "FAIL: see above"
echo "result: $OUT"
exit "$bad"
__PATCH__
diff --git a/.ail-version b/.ail-version
index f0951d36..37538b4e 100644
--- a/.ail-version
+++ b/.ail-version
@@ -1 +1 @@
-e2f012db6fb72efb8f328c5539a8079931e384f7
+1c4249584cf35e7d0e18d9813956e998fe86bc19
diff --git a/docs/USAGE.md b/docs/USAGE.md
index 4fe1cfb5..b44850db 100644
--- a/docs/USAGE.md
+++ b/docs/USAGE.md
@@ -1695,15 +1695,18 @@ to load; a test of whether mapped pages slow the decoder's streaming of the weig
 `--gpu` ([src/media/whisper_gpu.ail](../src/media/whisper_gpu.ail)) runs the encoder on the
 system's GPU through `std.gpu` (Metal, Vulkan or CUDA): the activations stay on the device from
 the mel frames to the encoder's output, one command buffer a block, and the decoder stays on
-the CPU. The encoder's weights are widened to single precision at load, twice their size in the
-file (2.5 GB for 32 layers of 1,280), until `std.gpu` has a product over half-precision weights
-(kksimp/ail#2784). Sums are single precision in the GPU's order, so the numbers are not the CPU
-encoder's bits. A window the GPU fails runs on the CPU, with a line on standard error.
-`AIL_LLM_WHISPER_GPU_CHECK=1` also runs the CPU encoder on every window and prints how far
-apart they are; `AIL_LLM_WHISPER_GPU_ATT=flash` takes Metal's flash attention (keys and values
-in half precision) in place of the single-precision one; `AIL_LLM_WHISPER_PROF=1` prints the
-time the weights took. On Metal the products run in tiles of 64 x 64; `AIL_GPU_CONV_TILE=128`
-takes `std.gpu.conv`'s default of 128 x 128.
+the CPU. The products read the file's half-precision weights where they lie (on Metal the file's
+own pages, no copy). Where a device cannot run those kernels (a Vulkan device without SIMD
+groups of 32 or 64 lanes), or with `AIL_LLM_WHISPER_GPU_W=f32`, the weights are widened to
+single precision at load, twice their size in the file (2.5 GB for 32 layers of 1,280). Sums are
+single precision in the GPU's order, so the numbers are not the CPU encoder's bits. A window the
+GPU fails runs on the CPU, with a line on standard error. `AIL_LLM_WHISPER_GPU_CHECK=1` also
+runs the CPU encoder on every window and prints how far apart they are. With the half-precision
+weights Metal takes its flash attention (keys and values in half precision);
+`AIL_LLM_WHISPER_GPU_ATT=f32` takes the single-precision one, and `flash` the flash one with
+either weights. `AIL_LLM_WHISPER_PROF=1` prints the time the weights took. On Metal the
+single-precision products run in tiles of 64 x 64; `AIL_GPU_CONV_TILE=128` takes `std.gpu.conv`'s
+default of 128 x 128.
 
 Greedy decoding takes one token a step through `decode_tok1`
 ([src/media/whisper_dec.ail](../src/media/whisper_dec.ail)): each decoder layer's matrices,
diff --git a/src/media/whisper_gpu.ail b/src/media/whisper_gpu.ail
index e6b2c8c2..5e9d6d45 100644
--- a/src/media/whisper_gpu.ail
+++ b/src/media/whisper_gpu.ail
@@ -1,21 +1,28 @@
 # The speech recognizer's audio encoder on the GPU (`whisper --gpu`): the two convolutions, every block and the final
 # norm of a window, with the activations on the device from the mel frames to the encoder's output. The decoder stays on
-# the CPU. Every product is std.gpu.conv's windowed product with `step` = the row (a dense f32 product; with overlapping
-# windows, the convolutions), the attention std.gpu.dit's over every position, the layer norms its `ln_mod` with the
-# weight less one as the scale. `WHG_MSL` holds the two steps std has no job for yet (kksimp/ail#2784): half to single
-# precision, once a matrix at load, and the exact GELU. The weights are single precision on the device, so the encoder
-# takes twice its size in the file (2.5 GB for 32 layers of 1,280); a product over half-precision weights replaces that
-# when std.gpu has one. f32 sums in the GPU's order: not the CPU path's bits.
+# the CPU. The layer norms are std.gpu.dit's `ln_mod` with the weight less one as the scale. Two forms of the products:
+# - half precision (the default where `dev.msl_simd()`): std.gpu.dense's and `conv.open2`'s products read the file's
+#   half-precision weights where they lie, one buffer over the encoder's part of the file (on Metal its own pages, no
+#   copy). The GELU is in the product, and a block's two residuals are added by the products that end them.
+# - single precision (elsewhere, or AIL_LLM_WHISPER_GPU_W=f32): std.gpu.conv's windowed product with `step` = the row, over
+#   weights widened at load, twice the encoder's size in the file. `WHG_MSL` holds its two extra steps, the widening and
+#   the exact GELU.
+# The attention is Metal's flash attention with the half form (keys and values in half precision, every query over every
+# key), else std.gpu.dit's in single precision; AIL_LLM_WHISPER_GPU_ATT=flash or f32 chooses. f32 sums in the GPU's order:
+# not the CPU path's bits.
 use std.env
 use std.gpu
 use std.gpu.conv
+use std.gpu.dense
 use std.gpu.dit
 use std.gpu.quant
 use std.time
 
-## A matrix (`rows` outputs of `cols` numbers) in f32, and its bias.
+## A matrix (`rows` outputs of `cols` numbers) and its bias: f32 from the start of `w`, or with `WhGpu.hp` f16 from number
+## `wat` of the file's buffer.
 struct WhgLin
     w gpu.Buffer
+    wat int
     b gpu.Buffer
     rows int
     cols int
@@ -32,13 +39,21 @@ struct WhgBlock
     up WhgLin
     down WhgLin
 
+## The products over half-precision weights: `up` ends with the GELU, `cv` is the convolutions'.
+struct WhgHalf
+    p dense.Product
+    up dense.Product
+    cv conv.Conv2
+
 ## The encoder on the device with the buffers of one window.
 pub struct WhGpu
     dev gpu.Device
     cv conv.Conv
     dk dit.DitKernels
     gelu_p gpu.Pipeline
-    ## The flash attention (Metal, `AIL_LLM_WHISPER_GPU_ATT=flash`), else empty: `dit_attn`.
+    ## The half-precision form's products; empty: the single-precision form.
+    hp List[WhgHalf]
+    ## The flash attention (Metal), else empty: `dit_attn`.
     flash List[gpu.Pipeline]
     c1 WhgLin
     c2 WhgLin
@@ -104,13 +119,44 @@ fn whg_lins(dev gpu.Device, widen gpu.Pipeline, m WhWModel, names List[str]) Lis
         jobs.push(gpu.Job(p: widen, bufs: [h, w], consts: [n], n: n))
         src.push(h)
         b := m.vec("{name}.bias")
-        out.push(WhgLin(w: w, b: whg_vec(dev, b)?, rows: t.rows, cols: t.cols, has_b: b.len() > 0))
+        out.push(WhgLin(w: w, wat: 0, b: whg_vec(dev, b)?, rows: t.rows, cols: t.cols, has_b: b.len() > 0))
     dev.run_all(jobs) else e
         return whg_err(e)
     for h in src
         h.release()
     out
 
+## The matrices `names` where they lie in the file: one buffer over the span that holds them all.
+fn whg_file(dev gpu.Device, m WhWModel, names List[str]) List[WhgLin] ! Fail
+    mut lo := m.d.len()
+    mut hi := 0
+    for name in names
+        t := m.mat("{name}.weight")
+        if t.off % 2 != 0
+            return Fail(msg: "whisper --gpu: {name} starts at an odd byte of the file; AIL_LLM_WHISPER_GPU_W=f32 copies it")
+        lo = lo.min(t.off)
+        hi = hi.max(t.off + 2 * t.rows * t.cols)
+    # A buffer over the file's own pages starts at a multiple of 16 bytes (`Device.map_range`).
+    lo = lo / 16 * 16
+    w := dev.map_range(m.d, lo, hi - lo) else e
+        return whg_err(e)
+    mut out := List[WhgLin]()
+    for name in names
+        t := m.mat("{name}.weight")
+        b := m.vec("{name}.bias")
+        out.push(WhgLin(w: w, wat: (t.off - lo) / 2, b: whg_vec(dev, b)?, rows: t.rows, cols: t.cols, has_b: b.len() > 0))
+    out
+
+## The products over half-precision weights.
+fn whg_half(dev gpu.Device) WhgHalf ! Fail
+    p := dense.open(dev, dense.Kind()) else e
+        return whg_err(e)
+    up := dense.open(dev, dense.Kind(gelu: true)) else e
+        return whg_err(e)
+    c := conv.open2(dev, conv.Kind2(f16: true)) else e
+        return whg_err(e)
+    WhgHalf(p: p, up: up, cv: c)
+
 ## The encoder of `m` on the system's GPU.
 pub fn wh_gpu_open(m WhWModel) WhGpu ! Fail
     t0 := time.mono_ns()
@@ -137,20 +183,38 @@ pub fn wh_gpu_open(m WhWModel) WhGpu ! Fail
         return whg_err(e)
     gelu_p := lib.pipeline(dev, "whg_gelu") else e
         return whg_err(e)
+    mut hp := List[WhgHalf]()
+    if dev.msl_simd() and (env.get("AIL_LLM_WHISPER_GPU_W") else "") != "f32"
+        hp.push(whg_half(dev)?)
     mut flash := List[gpu.Pipeline]()
-    if (env.get("AIL_LLM_WHISPER_GPU_ATT") else "") == "flash"
+    want := env.get("AIL_LLM_WHISPER_GPU_ATT") else ""
+    if want == "flash" or (want == "" and not hp.is_empty() and not dev.spirv())
         fp := quant.attn_flash_mx_pipeline(dev, hd, quant.flash_mx_knob(nt)) else e
             return whg_err(e)
         flash.push(fp)
-    cs := whg_lins(dev, widen, m, ["encoder.conv1", "encoder.conv2"])?
-    if cs[0].cols != 3 * m.n_mels or cs[1].cols != 3 * ns
+    # The two convolutions, then six matrices a block.
+    mut names := ["encoder.conv1", "encoder.conv2"]
+    for l in 0..m.n_enc
+        for part in ["attn.query", "attn.key", "attn.value", "attn.out", "mlp1", "mlp2"]
+            names.push("encoder.blocks.{l}.{part}")
+    mut ws := List[WhgLin]()
+    if hp.is_empty()
+        # A block at a time, so the half-precision copies of one block at most are up at once.
+        mut i := 0
+        while i < names.len()
+            j := if i == 0 then 2 else i + 6
+            ws.extend(whg_lins(dev, widen, m, names[i..j])?)
+            i = j
+    else
+        ws = whg_file(dev, m, names)?
+    if ws[0].cols != 3 * m.n_mels or ws[1].cols != 3 * ns
         return Fail(msg: "whisper --gpu: unsupported convolutions")
     mut blocks := List[WhgBlock]()
     for l in 0..m.n_enc
         p := "encoder.blocks.{l}"
-        ws := whg_lins(dev, widen, m, ["{p}.attn.query", "{p}.attn.key", "{p}.attn.value", "{p}.attn.out", "{p}.mlp1", "{p}.mlp2"])?
-        blocks.push(WhgBlock(ln1: whg_norm(dev, m, "{p}.attn_ln")?, q: ws[0], k: ws[1], v: ws[2], o: ws[3],
-            ln2: whg_norm(dev, m, "{p}.mlp_ln")?, up: ws[4], down: ws[5]))
+        i := 2 + 6 * l
+        blocks.push(WhgBlock(ln1: whg_norm(dev, m, "{p}.attn_ln")?, q: ws[i], k: ws[i + 1], v: ws[i + 2], o: ws[i + 3],
+            ln2: whg_norm(dev, m, "{p}.mlp_ln")?, up: ws[i + 4], down: ws[i + 5]))
     if blocks.is_empty()
         return Fail(msg: "whisper --gpu: no encoder blocks")
     nh2 := if flash.is_empty() then 1 else nt * ns / 2
@@ -159,9 +223,10 @@ pub fn wh_gpu_open(m WhWModel) WhGpu ! Fail
         cv: cv,
         dk: dk,
         gelu_p: gelu_p,
+        hp: hp,
         flash: flash,
-        c1: cs[0],
-        c2: cs[1],
+        c1: ws[0],
+        c2: ws[1],
         blocks: blocks,
         ln_post: whg_norm(dev, m, "encoder.ln_post")?,
         pos: whg_vec(dev, wh_sinusoid_rows(nt, ns).flatten())?,
@@ -184,11 +249,15 @@ pub fn wh_gpu_open(m WhWModel) WhGpu ! Fail
     )
     if (env.get("AIL_LLM_WHISPER_PROF") else "") != ""
         att := if flash.is_empty() then "f32" else "flash"
-        io.eprint("whisper --gpu: {dev.name()}, {m.n_enc} layers up in {time.since_ms(t0)} ms, attention {att}")
+        wt := if hp.is_empty() then "f32" else "f16"
+        io.eprint("whisper --gpu: {dev.name()}, {m.n_enc} layers up in {time.since_ms(t0)} ms, weights {wt}, attention {att}")
     g
 
 ## The rows of `xb` by `a` plus its bias into `out`, and with `res` onto what `out` holds.
 fn WhGpu.lin(self, a WhgLin, xb gpu.Buffer, out gpu.Buffer, res bool) gpu.Job
+    if not self.hp.is_empty()
+        d := dense.Shape(rows: a.rows, cols: a.cols, ntok: self.nt, wat: a.wat, biased: a.has_b, add: res)
+        return self.hp[0].p.job(a.w, xb, a.b, out, d)
     z := self.zero
     s := conv.Shape(n: self.nt, heads: a.rows, k: a.cols, step: a.cols, xbase: 0, ch: a.cols, rj: a.cols, ostride: a.rows,
         om: 1, oa: 0, orows: self.nt, pw: a.rows, snake: false, res: res, bias: a.has_b)
@@ -244,30 +313,49 @@ fn WhGpu.block_jobs(self, b WhgBlock) List[gpu.Job]
         self.lin(b.v, self.n, self.vf, false),
     ]
     js.extend(self.attention())
-    js.extend([
-        self.lin(b.o, self.att, self.x, true),
-        self.norm(b.ln2),
-        self.lin(b.up, self.n, self.g, false),
-        self.gelu(self.g, self.nt * b.up.rows, self.zero, false),
-        self.lin(b.down, self.g, self.x, true),
-    ])
+    js.push(self.lin(b.o, self.att, self.x, true))
+    js.push(self.norm(b.ln2))
+    js.extend(self.lin_gelu(b.up, self.n, self.g))
+    js.push(self.lin(b.down, self.g, self.x, true))
     js
 
+## `lin`, then the GELU.
+fn WhGpu.lin_gelu(self, a WhgLin, xb gpu.Buffer, out gpu.Buffer) List[gpu.Job]
+    if self.hp.is_empty()
+        return [self.lin(a, xb, out, false), self.gelu(out, self.nt * a.rows, self.zero, false)]
+    d := dense.Shape(rows: a.rows, cols: a.cols, ntok: self.nt, wat: a.wat, biased: a.has_b)
+    [self.hp[0].up.job(a.w, xb, a.b, out, d)]
+
+## The mel frames through both convolutions, each with its GELU, plus the positions, into `self.x`.
+fn WhGpu.front(self) List[gpu.Job] ! Fail
+    nf := WH_N_FRAMES
+    if self.hp.is_empty()
+        return [
+            self.conv3(self.c1, self.mel, self.nm, 1, nf, self.h1, 1, nf + 2),
+            # The zero rows stay zero: GELU of 0 is 0.
+            self.gelu(self.h1, (nf + 2) * self.ns, self.zero, false),
+            self.conv3(self.c2, self.h1, self.ns, 2, self.nt, self.x, 0, self.nt),
+            self.gelu(self.x, self.nt * self.ns, self.pos, true),
+        ]
+    # Pictures one position wide, padding 1 of their own: the frames start after the mel buffer's zero row.
+    s1 := conv.Shape2(h: nf, w: 1, cin: self.nm, heads: self.ns, kh: 3, kw: 1, ph: 1, xat: self.nm, wat: self.c1.wat,
+        bias: self.c1.has_b, gelu: true)
+    s2 := conv.Shape2(h: nf, w: 1, cin: self.ns, heads: self.ns, kh: 3, kw: 1, sh: 2, ph: 1, wat: self.c2.wat,
+        bias: self.c2.has_b, gelu: true, res: true)
+    c := self.hp[0].cv
+    j1 := c.job(self.c1.w, self.mel, self.c1.b, self.zero, self.h1, s1) else e
+        return whg_err(e)
+    j2 := c.job(self.c2.w, self.h1, self.c2.b, self.pos, self.x, s2) else e
+        return whg_err(e)
+    [j1, j2]
+
 ## The encoder over one window of `WH_N_FRAMES` mel frames (`[frame][mel]`): `n_audio_ctx` rows of `n_state` numbers,
 ## as `WhWModel.encode`. One command buffer a block, committed as it is encoded.
 pub fn wh_gpu_encode(g WhGpu, mel List[float]) List[float] ! Fail
-    nf := WH_N_FRAMES
     mut rows := [0.0 for _i in 0..g.nm]
     rows.extend(mel)
     g.mel.write_f32(rows)
-    front := [
-        g.conv3(g.c1, g.mel, g.nm, 1, nf, g.h1, 1, nf + 2),
-        # The zero rows stay zero: GELU of 0 is 0.
-        g.gelu(g.h1, (nf + 2) * g.ns, g.zero, false),
-        g.conv3(g.c2, g.h1, g.ns, 2, g.nt, g.x, 0, g.nt),
-        g.gelu(g.x, g.nt * g.ns, g.pos, true),
-    ]
-    mut chunks := [front]
+    mut chunks := [g.front()?]
     for b in g.blocks
         chunks.push(g.block_jobs(b))
     chunks.push([g.norm(g.ln_post)])
