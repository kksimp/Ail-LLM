#!/usr/bin/env bash
# One Mac job (M2): `ail-llm demucs --gpu`, main against PR 597, and the two linear-layer variants. 180 s clip, REPS rounds,
# each round in another order; whole command and split times, peak memory, stems against main's. Then one run a variant with
# DM_GPU_TIME=2 for the linear layers' device time. Needs clip.wav from the earlier demucs jobs. Changes nothing outside W.
#   macshare run --project ail-llm --purpose "demucs: linear kernels, memory" --cpu 8 --mem 2500 --minutes 10 --gpu --quiet -- \
#     env OLD=/path/to/main/ail-llm NEW=/path/to/pr/ail-llm bash mac-demucs.sh
set -euo pipefail
export OLD="${OLD:?set OLD (build of main 6b32ab9d)}" NEW="${NEW:?set NEW (build of 5daddaee)}" REPS="${REPS:-3}"
export W="${W:-$HOME/ail-train-work/music-demucs2}"
export MODEL="${MODEL:-${DEMUCS_MLX_CACHE_DIR:-$HOME/.cache/demucs-mlx}/htdemucs.safetensors}"
export CLIP="${CLIP:-$W/clip.wav}"
ENGINE="${ENGINE:-$HOME/Documents/Projects/music/engine}"; PY="${PY:-$ENGINE/.venv-llm/bin/python}"
mkdir -p "$W"; cd "$W"
for f in "$OLD" "$NEW" "$MODEL" "$CLIP"; do [ -s "$f" ] || { echo "missing: $f" >&2; exit 1; }; done
exec "$PY" - <<'PY'
import hashlib, os, random, re, shutil, statistics as st, subprocess, sys, time, wave
import numpy as np
E = os.environ
kinds = [("main", E["OLD"], ""), ("PR, default", E["NEW"], ""), ("PR, dense", E["NEW"], "dense"), ("PR, bk32", E["NEW"], "bk32")]
out = open("linear-" + time.strftime("%Y-%m-%dT%H%MZ", time.gmtime()) + ".md", "w")
def put(s=""):
    print(s, flush=True); out.write(s + "\n"); out.flush()
put("# demucs --gpu on the M2: linear-layer kernels and memory, 180 s clip"); put()
for n in ("OLD", "NEW"):
    put(f"- {n}: sha256 {hashlib.sha256(open(E[n], 'rb').read()).hexdigest()[:16]}")
put(f"- load at the start: {os.getloadavg()[0]:.1f}")
names = ("drums", "bass", "other", "vocals")
def pcm(d):
    r = []
    for s in names:
        with wave.open(f"{d}/{s}.wav") as w: r.append(np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.int32))
    return r
def run(exe, opt, extra):
    d = "lin-out"; shutil.rmtree(d, ignore_errors=True)
    env = {**E, "DM_PROF": "1", **extra}; env.pop("AIL_DEMUCS_GPU", None)
    if opt: env["AIL_DEMUCS_GPU"] = opt
    t0 = time.monotonic()
    p = subprocess.run(["/usr/bin/time", "-l", exe, "demucs", E["MODEL"], E["CLIP"], "--gpu", "-o", d], env=env, capture_output=True, text=True, timeout=300)
    return time.monotonic() - t0, p, p.stdout + p.stderr, d
def valid(p, text):
    return p.returncode == 0 and not any(x in text for x in ("plain kernels", "on the CPU", "dense kernels:", "bk32"+" kernel"))
run(E["NEW"], "", {})  # the files into memory
wall, split, rss, footprint, diff, ref, failed = {}, {}, {}, {}, {}, None, 0
rnd = random.Random(1)
for r in range(int(E["REPS"])):
    order = kinds[:]; rnd.shuffle(order)
    if r == 0: order.sort(key=lambda k: k[0] != "main")
    for name, exe, o in order:
        t, p, text, d = run(exe, o, {})
        m = re.search(r"audio in ([\d.]+) s \(load (\d+) ms\)", text)
        if not valid(p, text) or not m:
            put(f"- {name}, round {r + 1}: not a valid run: {text.strip().splitlines()[-25:-18]}"); failed += 1; continue
        wall.setdefault(name, []).append(t); split.setdefault(name, []).append(float(m[1]))
        a = re.search(r"(\d+)\s+maximum resident set size", text); b = re.search(r"(\d+)\s+peak memory footprint", text)
        if a: rss.setdefault(name, []).append(int(a[1]) / 1e9)
        if b: footprint.setdefault(name, []).append(int(b[1]) / 1e9)
        if r == 0:
            for l in re.findall(r"^demucs GPU: .*activations.*$", text, re.M): put(f"- {name}: {l}")
        s = pcm(d)
        if name == "main" and ref is None: ref = s
        if ref is not None: diff[name] = max(diff.get(name, 0), max(int(np.abs(a - b).max()) for a, b in zip(s, ref)))
put(); put("| build | whole s, each round | median | split s, median | peak RSS GB | peak footprint GB | largest difference from main, 16-bit steps |"); put("|---|---|---|---|---|---|---|")
med = lambda x: f"{st.median(x):.2f}" if x else ""
for name, _, _ in kinds:
    if name not in wall: continue
    put(f"| {name} | {', '.join(f'{x:.2f}' for x in wall[name])} | {med(wall[name])} | {med(split[name])} | {med(rss.get(name))} | {med(footprint.get(name))} | {diff.get(name, '')} |")
put(); put("## Device time of the transformer's linear layers, one run each (DM_GPU_TIME=2: only shares compare)"); put()
for name, exe, o in kinds[1:]:
    t, p, text, d = run(exe, o, {"DM_GPU_TIME": "2"})
    rows = [(int(us), tag) for us, tag in re.findall(r"demucs-gpu-stage (\d+) us \d+ jobs: (.*)", text)]
    lin = sum(us for us, tag in rows if tag.startswith("tr 1x1"))
    tr = sum(us for us, tag in rows if tag.startswith("tr "))
    put(f"- {name}: linear layers {lin / 1e6:.2f} s, transformer {tr / 1e6:.2f} s, all kernels {sum(us for us, _ in rows) / 1e6:.2f} s")
shutil.rmtree("lin-out", ignore_errors=True)
sys.exit(1 if failed else 0)
PY
