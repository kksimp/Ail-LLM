#!/usr/bin/env bash
# Lane demucs-2, one Mac job (M2): which kernel options make `ail-llm demucs --gpu` fastest. Every option on the same 180 s clip,
# REPS rounds, each round in another order, whole commands timed; then each option's stems against the default's.
# Uses what mac-gpu-vs-mlx.sh left in W: clip.wav (180 s, 16-bit stereo). Changes no app and no model, stops only its own runs.
#   macshare run --project ail-llm --purpose "demucs: gpu options" --cpu 8 --mem 2500 --minutes 12 --gpu --quiet -- \
#     env EXE=/path/to/ail-llm bash mac-options.sh          (est.: 28 runs of 11.5 s, 6 min; one OLD binary: 1 min more)
# OLD=/path/to/ail-llm also times an older build with the default options.
set -euo pipefail
export EXE="${EXE:?set EXE}" OLD="${OLD:-}" REPS="${REPS:-4}" W="${W:-$HOME/ail-train-work/music-demucs2}"
export MODEL="${MODEL:-${DEMUCS_MLX_CACHE_DIR:-$HOME/.cache/demucs-mlx}/htdemucs.safetensors}"
ENGINE="${ENGINE:-$HOME/Documents/Projects/music/engine}"; PY="${PY:-$ENGINE/.venv-llm/bin/python}"
cd "$W"; export CLIP="${CLIP:-$W/clip.wav}"
for f in "$EXE" "$MODEL" "$CLIP"; do [ -s "$f" ] || { echo "missing: $f" >&2; exit 1; }; done
exec "$PY" - <<'PY'
import hashlib, os, random, re, shutil, statistics as st, subprocess, sys, time, wave
import numpy as np
E = os.environ
opts = ["", "nopf", "ftr2", "fbk16", "nopf ftr2", "nopf fbk16", "nopf ftr2 fbk16"]
kinds = [(o or "default", E["EXE"], o) for o in opts] + ([("OLD build", E["OLD"], "")] if E["OLD"] else [])
out = open("options-" + time.strftime("%Y-%m-%dT%H%MZ", time.gmtime()) + ".md", "w")
def put(s=""):
    print(s, flush=True); out.write(s + "\n"); out.flush()
put("# demucs --gpu options, M2, whole commands on a 180 s clip"); put()
for n in ("EXE", "OLD"):
    if E[n]: put(f"- {n}: sha256 {hashlib.sha256(open(E[n], 'rb').read()).hexdigest()[:16]}")
put(f"- load at the start: {os.getloadavg()[0]:.1f}"); put()
wall, split, load, stems = {}, {}, {}, {}
rnd = random.Random(1)
names = ("drums", "bass", "other", "vocals")
def pcm(d):
    r = []
    for s in names:
        with wave.open(f"{d}/{s}.wav") as w: r.append(np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.int32))
    return r
subprocess.run([E["EXE"], "demucs", E["MODEL"], E["CLIP"], "--gpu", "-o", "opt-warm"], capture_output=True)  # the files into memory
failed = 0
for r in range(int(E["REPS"])):
    order = kinds[:]; rnd.shuffle(order)
    for name, exe, o in order:
        d = "opt-out"; shutil.rmtree(d, ignore_errors=True)
        env = {**E, "DM_PROF": "1"}; env.pop("AIL_DEMUCS_GPU", None)
        if o: env["AIL_DEMUCS_GPU"] = o
        t0 = time.monotonic()
        p = subprocess.run([exe, "demucs", E["MODEL"], E["CLIP"], "--gpu", "-o", d], env=env, capture_output=True, text=True, timeout=180)
        t = time.monotonic() - t0
        text = p.stdout + p.stderr
        m = re.search(r"audio in ([\d.]+) s \(load (\d+) ms\)", text)
        if p.returncode or not m or "plain kernels" in text or "runs on the CPU" in text or "running on the CPU" in text:
            put(f"- {name}, round {r + 1}: not a valid run: {text.strip().splitlines()[-1:]}"); failed += 1; continue
        wall.setdefault(name, []).append(t); split.setdefault(name, []).append(float(m[1])); load.setdefault(name, []).append(int(m[2]))
        for l in re.findall(r"^(?:load: .*|stems written: .*)$", text, re.M):
            if r == 0 and name == "default": put(f"- {l}")
        if name not in stems: stems[name] = pcm(d)
put(); put("| options | whole s, each round | median | split s, median | load ms, median | largest difference from the default, 16-bit steps |"); put("|---|---|---|---|---|---|")
for name, _, _ in kinds:
    if name not in wall: continue
    df = "" if "default" not in stems else max(int(np.abs(a - b).max()) for a, b in zip(stems[name], stems["default"]))
    put(f"| {name} | {', '.join(f'{x:.2f}' for x in wall[name])} | {st.median(wall[name]):.2f} | {st.median(split[name]):.2f} | {st.median(load[name]):.0f} | {df} |")
for d in ("opt-out", "opt-warm"): shutil.rmtree(d, ignore_errors=True)
sys.exit(1 if failed else 0)
PY
