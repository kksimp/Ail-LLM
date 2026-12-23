#!/usr/bin/env bash
# Lane small-audio, second PC job (WSL2, RTX 3070), 2026-12-23: `ail-llm demucs --gpu` on CUDA with its plain kernels
# against its transformer linear layers on std.gpu.dense, at the pinned AIL and with AIL PR 3033's tensor-core products.
# Run after pc-gpu.sh: it reuses that job's folder (model, mix20.wav, mix180.wav, Python venv). Folder-local, deletes
# nothing. Book: 12 cores, 3 GB, the GPU, about 15 minutes with the three builds. Run: bash pc-dense.sh
set -uo pipefail
WORK="${WORK:-$HOME/ail-work/small-audio-gpu}"
LLM_BRANCH=5daddaee080777be8575fffc58986e5b2c5acb63   # Ail-LLM PR 597
AIL_3033=a3303e6c960cb3eef66c80f9c1d3e523b42b4a6d     # AIL PR 3033's head
STAMP="$(date -u +%Y%m%dT%H%MZ)"; RES="$WORK/results-dense-$STAMP"
mkdir -p "$RES"
log() { echo "[$(date +%T)] $*" | tee -a "$RES/summary.txt"; }
export AIL_GPU=cuda
PY="$WORK/venv/bin/python"; DM="$WORK/htdemucs.safetensors"
for f in "$PY" "$DM" "$WORK/mix20.wav" "$WORK/mix180.wav"; do [ -e "$f" ] || { log "missing $f: run pc-gpu.sh first"; exit 1; }; done
cat > "$WORK/patch_dense.py" <<'PYEOF'
# demucs on CUDA: let AIL_DEMUCS_GPU=dense take std.gpu.dense; `split` also asks for AIL PR 3033's tensor-core product.
import sys
p = sys.argv[1] + '/src/media/demucs_gpu.ail'
s = open(p).read()
a = 'if knob.contains("dense") and dev.msl_simd() and not dev.spirv()\n'
assert a in s
s = s.replace(a, 'if knob.contains("dense") and dev.msl_simd() and (not dev.spirv() or dev.cuda())\n')
if len(sys.argv) > 2:
    for old, new in (('dense.Kind())', 'dense.Kind(split: true))'), ('dense.Kind(gelu: true))', 'dense.Kind(gelu: true, split: true))')):
        assert s.count(old) == 1, old
        s = s.replace(old, new)
open(p, 'w').write(s)
if len(sys.argv) > 2:
    # some unit tests build the older `Product` struct: set every test file aside in this job's own checkout
    import glob, os
    for t in glob.glob(sys.argv[1] + '/src/**/*_test.ail', recursive=True):
        os.rename(t, t + '.off')
PYEOF
[ -d "$WORK/ail-3033/.git" ] || git clone -q https://github.com/kksimp/ail "$WORK/ail-3033"
git -C "$WORK/ail-3033" fetch -q origin "$AIL_3033" && git -C "$WORK/ail-3033" checkout -q --detach "$AIL_3033"
(cd "$WORK/ail-3033" && ./ail version) >"$RES/ail-build.log" 2>&1 || { log "ail build FAILED"; tail -20 "$RES/ail-build.log"; exit 1; }
build() { # name patch-args AIL
    local d="$WORK/llm-$1"
    [ -d "$d/.git" ] || git clone -q https://github.com/kksimp/Ail-LLM "$d"
    git -C "$d" fetch -q origin "$LLM_BRANCH" && git -C "$d" checkout -q -f --detach "$LLM_BRANCH" || return 1
    if [ "$1" != plain ]; then
        find "$d/src" -name '*_test.ail.off' | while read -r t; do mv -f "$t" "${t%.off}"; done
        git -C "$d" checkout -q -f .
        "$PY" "$WORK/patch_dense.py" "$d" $2 || return 1
    fi
    (cd "$d" && if [ -n "$3" ]; then AIL="$3" ./run.sh build; else ./run.sh build; fi) >"$RES/build-$1.log" 2>&1
}
build plain "" "" || { log "build plain FAILED"; tail -30 "$RES/build-plain.log"; exit 1; }
build dense "" "" || log "build dense FAILED (see build-dense.log)"
build split split "$WORK/ail-3033/ail" || log "build split FAILED (see build-split.log)"
run() { # variant seconds outdir extra-env...
    local v="$1" s="$2" o="$3"; shift 3
    local words=""; [ "$v" != plain ] && words=dense
    local t0 t1; t0=$(date +%s%3N)
    env AIL_DEMUCS_GPU="$words" "$@" "$WORK/llm-$v/build/ail-llm" demucs "$DM" "$WORK/mix$s.wav" --gpu -o "$o" >"$RES/$v-$s.txt" 2>&1
    local rc=$?; t1=$(date +%s%3N)
    log "$v $s s: $((t1 - t0)) ms wall, exit $rc | $(grep -h -E '^demucs:|on the CPU|plain kernels|error' "$RES/$v-$s.txt" | tail -2 | tr '\n' ' ' | cut -c1-300)"
}
run plain 20 "$RES/warm"
for r in 1 2 3; do
    for v in plain dense split; do
        [ -x "$WORK/llm-$v/build/ail-llm" ] || continue
        run $v 20 "$RES/$v-out20"; run $v 180 "$RES/$v-out180"
    done
done
for v in dense split; do
    "$PY" - "$RES" $v <<'PYEOF' 2>&1 | tee -a "$RES/summary.txt"
import sys, numpy as np, soundfile as sf
r, v = sys.argv[1:]
for s in (20, 180):
    out = []
    for n in ("drums", "bass", "other", "vocals"):
        try:
            a, b = sf.read(f"{r}/{v}-out{s}/{n}.wav")[0], sf.read(f"{r}/plain-out{s}/{n}.wav")[0]
            out.append(f"{n} {np.abs(np.round((a - b) * 32768)).max():.0f}")
        except Exception as e: out.append(f"{n} missing")
    print(f"  {v} {s} s, largest difference from plain in 16-bit steps: " + ", ".join(out))
PYEOF
done
log "== device time by stage, one segment (DM_GPU_TIME=2: only the shares compare)"
for v in plain dense split; do
    [ -x "$WORK/llm-$v/build/ail-llm" ] || continue
    AIL_DEMUCS_GPU="$([ $v != plain ] && echo dense)" DM_GPU_TIME=2 "$WORK/llm-$v/build/ail-llm" demucs "$DM" "$WORK/mix20.wav" --gpu -o "$RES/$v-stage" 2>&1 | grep '^demucs-gpu-stage' >"$RES/$v-stages.txt"
    "$PY" - "$RES/$v-stages.txt" $v <<'PYEOF' | tee -a "$RES/summary.txt"
import re, sys, collections
t = collections.Counter()
for l in open(sys.argv[1]):
    m = re.match(r"demucs-gpu-stage (\d+) us (\d+) jobs: (\S+) ([^|]*)", l)
    if m: t[(m[3], m[4].strip())] += int(m[1])
print(f"  {sys.argv[2]}: all stages {sum(t.values()) / 1000:.0f} ms over the run; largest: " + ", ".join(f"{a} {b} {us / 1000:.0f} ms" for (a, b), us in t.most_common(10)))
PYEOF
done
log "done: $RES/summary.txt"
