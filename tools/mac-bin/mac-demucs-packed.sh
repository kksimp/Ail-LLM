#!/usr/bin/env bash
# One Mac job (M2): `ail-llm demucs --gpu` with the transformer's products and attention over packed fragments, against the
# kernels of main (`AIL_DEMUCS_GPU=loose`, same binary). (1) device time of the transformer's parts for each variant, 30 s of
# the clip, two rounds; (2) whole commands on 180 s, REPS rounds in random order: main's kernels, the default, and the
# fastest variant of (1); stems against main's.
#   bash mac-packed.sh        (this folder: ail-llm-demucs-*-macos.xz, or BIN=/path/to/ail-llm)
# Book: 4 cores, 2500 MB, 20 minutes, GPU, quiet. Needs clip.wav of the earlier demucs jobs. Downloads nothing, deletes nothing.
# Stops under 10 GB free disk or with Discord open.
set -euo pipefail
export D="$(cd "$(dirname "$0")" && pwd)" REPS="${REPS:-3}"
export W="${W:-$HOME/ail-train-work/music-demucs2}"
export MODEL="${MODEL:-${DEMUCS_MLX_CACHE_DIR:-$HOME/.cache/demucs-mlx}/htdemucs.safetensors}"
export CLIP="${CLIP:-$W/clip.wav}"
ENGINE="${ENGINE:-$HOME/Documents/Projects/music/engine}"; PY="${PY:-$ENGINE/.venv-llm/bin/python}"
export RES="$W/packed-$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$RES"; cd "$RES"
if [ -z "${BIN:-}" ]; then BIN="$RES/ail-llm"; xz -dc "$D"/ail-llm-demucs-*-macos.xz > "$BIN"; chmod +x "$BIN"; fi
export BIN
for f in "$BIN" "$MODEL" "$CLIP" "$PY"; do [ -s "$f" ] || { echo "missing: $f" >&2; exit 1; }; done
exec "$PY" - <<'PY'
import hashlib, os, random, re, statistics as st, subprocess, sys, time, wave
import numpy as np
E = os.environ
out = open("result.md", "w")
def put(s=""):
    print(s, flush=True); out.write(s + "\n"); out.flush()
def ok():
    s = os.statvfs(E["HOME"])
    if s.f_bavail * s.f_frsize < 10e9: put("STOP: under 10 GB free disk"); sys.exit(1)
    if subprocess.run(["pgrep", "-x", "Discord"], capture_output=True).returncode == 0: put("STOP: Discord is open"); sys.exit(1)
names = ("drums", "bass", "other", "vocals")
def pcm(d):
    r = []
    for s in names:
        with wave.open(f"{d}/{s}.wav") as w: r.append(np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.int32))
    return r
def run(knob, clip, extra, d):
    ok()
    env = {**E, "DM_PROF": "1", "AIL_DEMUCS_GPU": knob, **extra}
    t0 = time.monotonic()
    p = subprocess.run(["/usr/bin/time", "-l", E["BIN"], "demucs", E["MODEL"], clip, "--gpu", "-o", d], env=env, capture_output=True, text=True, timeout=300)
    text = p.stdout + p.stderr
    bad = p.returncode != 0 or any(x in text for x in ("plain kernels", "on the CPU", "demucs GPU packed"))
    if bad: put(f"- [{knob}]: not a valid run, exit {p.returncode}: {' / '.join(l for l in text.splitlines() if 'GPU' in l or 'rror' in l)[:600]}")
    return None if bad else (time.monotonic() - t0, text)
def far(a, b): return max(int(np.abs(x - y).max()) for x, y in zip(a, b))
def snr(a, b):
    e = sum(float(((x - y).astype(np.float64) ** 2).sum()) for x, y in zip(a, b)); t = sum(float((y.astype(np.float64) ** 2).sum()) for y in b)
    return "same samples" if e == 0 else f"{10 * np.log10(t / e):.1f} dB"
put(f"# demucs --gpu, packed transformer, {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}, load {os.getloadavg()[0]:.1f}, binary {hashlib.sha256(open(E['BIN'], 'rb').read()).hexdigest()[:16]}")
with wave.open(E["CLIP"]) as w:
    ch, sw, fr = w.getnchannels(), w.getsampwidth(), w.getframerate(); data = w.readframes(30 * fr)
with wave.open("clip30.wav", "wb") as w: w.setnchannels(ch); w.setsampwidth(sw); w.setframerate(fr); w.writeframes(data)
variants = ["loose", "nocv wide", "wide", "nocv", "", "kv16", "fl", "pan0", "pan2", "pan8", "tr1", "tr3", "tr4", "tr1 nb2", "tr2 nb2", "tr4 nb2", "win256", "win512", "win1024", "hid16", "hid16 win512"]
label = lambda k: {"loose": "main's kernels", "": "default"}.get(k, k)
run("loose", "clip30.wav", {}, "warm"); run("", "clip30.wav", {}, "warm")
T = {}; far30 = {}; ref = None
for r in range(2):
    for k in (variants if r == 0 else variants[::-1]):
        d = "v-" + (k.replace(" ", "-") or "default")
        got = run(k, "clip30.wav", {"DM_GPU_TIME": "2"}, d)
        if not got: continue
        rows = [(int(us), tag) for us, tag in re.findall(r"demucs-gpu-stage (\d+) us \d+ jobs: (.*)", got[1])]
        part = lambda f: sum(us for us, tag in rows if f(tag)) / 1e3
        v = (part(lambda t: t.startswith("tr 1x1")), part(lambda t: t.startswith("tr attention")), part(lambda t: t.startswith("tr ")),
             part(lambda t: not t.startswith("tr ") and "1x1" in t), part(lambda t: "conv" in t), part(lambda t: True))
        T.setdefault(k, []).append(v)
        if r == 0:
            s = pcm(d)
            if k == "loose": ref = s
            if ref is not None: far30[k] = f"{far(s, ref)} steps, {snr(s, ref)}"
            if k in ("loose", ""):
                open(f"stages-{label(k).split()[0]}.txt", "w").write("\n".join(f"{us} {t}" for us, t in sorted(rows, reverse=True)))
put(); put("## Device time, 30 s, ms (each kind of job in a buffer of its own; the better of two rounds)"); put()
put("| kernels | linear layers | attention | transformer | other 1x1 | convolutions | all | stems against main's kernels |"); put("|---|---|---|---|---|---|---|---|")
for k in variants:
    if k in T: put(f"| {label(k)} | " + " | ".join(f"{min(x):.0f}" for x in zip(*T[k])) + f" | {far30.get(k, '')} |")
new = [k for k in T if k != "loose"]
if not new or "loose" not in T: put("STOP: nothing to compare"); sys.exit(1)
tr = lambda k: min(v[2] for v in T[k])
best = min(new, key=tr)
# the best attention shape with the best window of the feed-forward step, when both are not in one variant
att = min((k for k in T if k in ("", "pan0", "pan2", "pan8", "tr1", "tr3", "tr4", "tr1 nb2", "tr2 nb2", "tr4 nb2")), key=lambda k: min(v[1] for v in T[k]), default="")
win = min((k for k in T if k in ("", "win256", "win512", "win1024")), key=lambda k: min(v[0] for v in T[k]), default="")
both = f"{att} {win}".strip()
kinds = list(dict.fromkeys(["loose", "", best, both]))
put(); put(f"fastest transformer: {label(best)}; attention shape {att or 'default'}, window {win or 'none'}")
wall, split, foot, diff, ref = {}, {}, {}, {}, None
rnd = random.Random(1)
for r in range(int(E["REPS"])):
    order = kinds[:]; rnd.shuffle(order)
    if r == 0: order.sort(key=lambda k: k != "loose")
    for k in order:
        d = "w-" + (k.replace(" ", "-") or "default"); got = run(k, E["CLIP"], {}, d)
        if not got: continue
        t, text = got; m = re.search(r"audio in ([\d.]+) s \(load (\d+) ms\)", text)
        wall.setdefault(k, []).append(t)
        if m: split.setdefault(k, []).append(float(m[1]))
        b = re.search(r"(\d+)\s+peak memory footprint", text)
        if b: foot.setdefault(k, []).append(int(b[1]) / 1e9)
        if r == 0:
            for l in re.findall(r"^demucs GPU: .*activations.*$", text, re.M): put(f"- {label(k)}: {l}")
            s = pcm(d)
            if k == "loose": ref = s
            if ref is not None: diff[k] = f"{far(s, ref)} steps, {snr(s, ref)}"
put(); put("## Whole command, 180 s"); put()
put("| kernels | whole s, each round | median | split s, median | footprint GB | stems against main's kernels |"); put("|---|---|---|---|---|---|")
for k in kinds:
    if k in wall: put(f"| {label(k)} | {', '.join(f'{x:.2f}' for x in wall[k])} | {st.median(wall[k]):.2f} | {st.median(split.get(k) or [0]):.2f} | {st.median(foot.get(k) or [0]):.2f} | {diff.get(k, '')} |")
put(); put(f"done, load {os.getloadavg()[0]:.1f}, results in {os.getcwd()} (WAVs, about 500 MB)")
PY
