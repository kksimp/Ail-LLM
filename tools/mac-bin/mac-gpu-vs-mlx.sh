#!/usr/bin/env bash
# Lane demucs-2, one Mac job (M2): how long one 3 minute song takes to split into four stems with
#   ail-llm `demucs --gpu`, ail-llm `demucs` (CPU), and the engine's `demucs-mlx -n htdemucs -b 1 --seed 0`,
# two runs each on the same 44.1 kHz clip, as whole commands (start to files written), then the stems compared.
# After that comparison, two more --gpu runs split the time: one with the job list as it is (GPU busy and idle time), one with
# each kind of job submitted on its own (shares by kind, the three slowest convolutions). SPLIT=0 leaves them out.
# Only timing: it changes no app and no model. It stops only processes it started itself.
#
# Two bookings (estimates marked est.; nothing here has run on the Mac yet):
#   build:  macshare run --project ail-llm --purpose "demucs timing: build" --cpu 4 --mem 7500 --minutes 60 -- \
#             env BUILD_ONLY=1 bash mac-gpu-vs-mlx.sh
#   timing: macshare run --project ail-llm --purpose "demucs timing: gpu, cpu, mlx" --cpu 8 --mem 5000 --minutes 30 --gpu --quiet -- \
#             env SKIP_BUILD=1 bash mac-gpu-vs-mlx.sh          (est.: 18 min, 5000 MB peak)
# To time a build that is already there: EXE=/path/to/ail-llm SKIP_BUILD=1 (the report prints its hash).
# Settings: REF (Ail-LLM commit), CLIP (a .wav; default: the largest-enough song in engine/outputs), SECS (180), REPS (2),
#   TOOLS (which of "gpu cpu mlx" run), LIMIT (seconds one run may take, 420), MEM_MB (a run over this is stopped, 5000).
# Result: ~/ail-train-work/music-demucs2/result-DATE.md, printed too. No song names or paths are written into it.
set -euo pipefail
REF="${REF:-d8b0b96c6eb9cf8ac407cda8993e9926078c1b1f}"   # PR 509 on main c30f96bd (AIL e2f012db)
export SECS="${SECS:-180}" REPS="${REPS:-2}" LIMIT="${LIMIT:-420}" MEM_MB="${MEM_MB:-5000}" REF
ENGINE="${ENGINE:-$HOME/Documents/Projects/music/engine}"
W="${W:-$HOME/ail-train-work/music-demucs2}"; mkdir -p "$W"; cd "$W"
log() { echo "[$(date -u +%H:%M:%S)] $*" >&2; }
free_gb() { df -Pk "$W" | awk 'NR==2{print int($4/1048576)}'; }
[ "$(free_gb)" -ge 11 ] || { log "stopping: $(free_gb) GB free, needs 11 (the 10 GB rule plus 1 GB of work files)"; exit 1; }

export EXE="${EXE:-$W/Ail-LLM/build/ail-llm}"
if [ -z "${SKIP_BUILD:-}" ]; then
  [ -d Ail-LLM/.git ] || git clone -q https://github.com/kksimp/Ail-LLM
  git -C Ail-LLM fetch -q origin "$REF"
  git -C Ail-LLM checkout -q --detach "$REF"
  log "building ail-llm $(git -C Ail-LLM rev-parse --short HEAD)"
  (cd Ail-LLM && ./run.sh build) > build.log 2>&1 || { tail -20 build.log >&2; log "the build failed"; exit 1; }
  # What was built, so a timing booking can't run an older binary under a newer name.
  echo "$REF $(shasum -a 256 "$EXE" | cut -c1-16)" > built.txt
  log "built $(cat built.txt)"
fi
[ -z "${BUILD_ONLY:-}" ] || exit 0
[ -x "$EXE" ] || { log "no ail-llm at $EXE: run the build booking first"; exit 1; }
if [ "$EXE" = "$W/Ail-LLM/build/ail-llm" ] && [ "$(cat built.txt 2>/dev/null)" != "$REF $(shasum -a 256 "$EXE" | cut -c1-16)" ]; then
  log "the binary is not the build of $REF: run the build booking first"; exit 1
fi

export DMX="$ENGINE/.venv-llm/bin/demucs-mlx" PY="$ENGINE/.venv-llm/bin/python"
[ -x "$DMX" ] && [ -x "$PY" ] || { log "no demucs-mlx in $ENGINE/.venv-llm"; exit 1; }
export MODEL="${MODEL:-${DEMUCS_MLX_CACHE_DIR:-$HOME/.cache/demucs-mlx}/htdemucs.safetensors}"
[ -s "$MODEL" ] || { log "no htdemucs.safetensors in the demucs-mlx cache"; exit 1; }

# The clip: SECS seconds of 16-bit stereo at 44.1 kHz, so no tool resamples and all three read the same samples.
if [ -z "${CLIP:-}" ]; then
  CLIP="$(find "$ENGINE/outputs" -name '*.wav' -size +30M 2>/dev/null | grep -v -i -E 'stems|vocals|drums|bass|other' | sort | head -1 || true)"
fi
[ -s "$CLIP" ] || { log "no song over 30 MB in engine/outputs: set CLIP=/path/song.wav"; exit 1; }
afconvert -f WAVE -d LEI16@44100 -c 2 "$CLIP" full.wav

cat > job.py <<'PYEOF'
import hashlib, os, platform, re, shutil, signal, subprocess, sys, time, wave
import numpy as np
E = os.environ
secs, reps, limit, mem_mb = int(E["SECS"]), int(E["REPS"]), int(E["LIMIT"]), int(E["MEM_MB"])
timer = E.get("TIMER", "/usr/bin/time")
stems = ("drums", "bass", "other", "vocals")
stamp = time.strftime("%Y-%m-%dT%H%MZ", time.gmtime())
out = open(f"result-{stamp}.md", "w")

def put(s=""):
    print(s, flush=True)
    out.write(s + "\n"); out.flush()

def sh(*a):
    return subprocess.run(a, capture_output=True, text=True).stdout.strip()

# The clip, looped when the song is shorter than SECS.
with wave.open("full.wav") as r:
    assert (r.getnchannels(), r.getsampwidth(), r.getframerate()) == (2, 2, 44100), r.getparams()
    x = np.frombuffer(r.readframes(r.getnframes()), "<i2").reshape(-1, 2)
n = secs * 44100
looped = len(x) < n
x = np.tile(x, (-(-n // len(x)), 1))[:n]
with wave.open("clip.wav", "wb") as o:
    o.setnchannels(2); o.setsampwidth(2); o.setframerate(44100); o.writeframes(x.tobytes())
os.remove("full.wav")
if np.abs(x).max() < 300:
    sys.exit("the clip is silent: set CLIP")

def tree_mb(root):
    """Resident MB of `root` and its descendants."""
    kids, rss = {}, {}
    for l in sh("ps", "-axo", "pid=,ppid=,rss=").splitlines():
        p, pp, r = map(int, l.split())
        kids.setdefault(pp, []).append(p); rss[p] = r
    todo, total = [root], 0
    while todo:
        p = todo.pop(); total += rss.get(p, 0); todo += kids.get(p, [])
    return total // 1024

def run(name, cmd, dirname, env={}):
    shutil.rmtree(dirname, ignore_errors=True)
    lf = f"log-{name}.txt"
    t0 = time.monotonic(); killed = ""
    with open(lf, "w") as f:
        # Its own process group, so a stop reaches this run and nothing else.
        p = subprocess.Popen([timer, "-l"] + cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True,
            env={**E, **env})
        while True:
            try:
                p.wait(timeout=2); break
            except subprocess.TimeoutExpired:
                if time.monotonic() - t0 > limit: killed = f"stopped after {limit} s"
                elif tree_mb(p.pid) > mem_mb: killed = f"stopped over {mem_mb} MB"
                if killed:
                    os.killpg(p.pid, signal.SIGKILL); p.wait(); break
    text = open(lf, errors="replace").read()
    def num(pat, div=1.0):
        m = re.search(pat, text)
        return float(m.group(1)) / div if m else None
    res = dict(name=name, rc=p.returncode, note=killed,
        wall=num(r"([\d.]+)\s+real"), user=num(r"([\d.]+)\s+user"),
        rss=num(r"(\d+)\s+maximum resident", 1048576), foot=num(r"(\d+)\s+peak memory footprint", 1048576),
        split=num(r"s of audio in ([\d.]+) s"), load=num(r"\(load (\d+) ms"))
    res["text"] = text
    # `--gpu` falls back to the CPU with a message and exit 0: that run is not a GPU time.
    if "on the CPU" in text: res["note"] = (res["note"] + " FELL BACK TO THE CPU").strip()
    if p.returncode != 0 and not killed:
        res["note"] = f"exit {p.returncode}"
        print(text[-1500:], file=sys.stderr)
    if not res["note"]:
        for s in stems:
            if not os.path.exists(f"{dirname}/{s}.wav"): res["note"] = f"no {s}.wav"
    return res

ail = [E["EXE"], "demucs", E["MODEL"], "clip.wav"]
tools = {
    "gpu": (ail + ["-o", "ail-gpu", "--gpu"], "ail-gpu", "ail-llm --gpu"),
    "cpu": (ail + ["-o", "ail-cpu"], "ail-cpu", "ail-llm CPU"),
    "mlx": ([E["DMX"], "-n", "htdemucs", "-b", "1", "--seed", "0", "-o", "mlx", "clip.wav"], "mlx/clip", "demucs-mlx"),
}
want = E.get("TOOLS", "gpu cpu mlx").split()
sha = hashlib.sha256(open(E["EXE"], "rb").read()).hexdigest()[:16]
built = open("built.txt").read().split() if os.path.exists("built.txt") else ["", ""]
src = built[0][:9] if built[1:] == [sha] else "commit unknown"
ver = sh(E["PY"], "-c", 'import importlib.metadata as m; print(m.version("demucs-mlx"))')
put(f"# Demucs on the Mac: --gpu, CPU, demucs-mlx ({stamp})")
put(f"{sh('sysctl', '-n', 'machdep.cpu.brand_string') or platform.machine()}; ail-llm {src} (binary {sha}); demucs-mlx {ver}; "
    f"{secs} s clip at 44.1 kHz{', looped from a shorter song' if looped else ''}; load at start {os.getloadavg()[0]:.1f}")
put()
put("Wall is the whole command, model load and file writing included.")
put()
put("| run | wall s | split only s | CPU s | max RSS MB | peak footprint MB | note |")
put("|---|---|---|---|---|---|---|")
got = {}
f = lambda v, d=0: "-" if v is None else f"{v:.{d}f}"
for i in range(reps):
    # Second round in reverse, so no tool always runs on the warmest machine.
    for k in (want if i % 2 == 0 else want[::-1]):
        cmd, d, label = tools[k]
        r = run(f"{k}-{i + 1}", cmd, d)
        put(f"| {label} {i + 1} | {f(r['wall'], 2)} | {f(r['split'], 1)} | {f(r['user'])} | {f(r['rss'])} | {f(r['foot'])} | {r['note']} |")
        got.setdefault(k, []).append(r)
        time.sleep(float(E.get("REST", "10")))
put()
best = {k: min((r["wall"] for r in v if not r["note"] and r["wall"]), default=None) for k, v in got.items()}
for a, b in (("gpu", "cpu"), ("gpu", "mlx"), ("cpu", "mlx")):
    if best.get(a) and best.get(b):
        med = lambda k: float(np.median([r["wall"] for r in got[k] if not r["note"] and r["wall"]]))
        put(f"- medians: {tools[a][2]} {med(a):.2f} s, {tools[b][2]} {med(b):.2f} s")
        put(f"- {tools[a][2]} takes {best[a] / best[b]:.2f}x the time of {tools[b][2]} (best runs, {best[a]:.1f} s and {best[b]:.1f} s)")

def rd(p):
    with wave.open(p) as r:
        assert r.getsampwidth() == 2 and r.getframerate() == 44100, (p, r.getparams())
        return np.frombuffer(r.readframes(r.getnframes()), "<i2").astype(np.float64).reshape(-1, r.getnchannels()) / 32768
put()
put("Stems, 16-bit files, SNR in dB (first against second):")
put()
put("| | " + " | ".join(stems) + " |")
put("|---|---|---|---|---|")
ok = {k for k, v in got.items() if not v[-1]["note"]}
for a, b in (("gpu", "cpu"), ("gpu", "mlx"), ("cpu", "mlx")):
    if not {a, b} <= ok: continue
    row = []
    for s in stems:
        p, q = rd(f"{tools[a][1]}/{s}.wav"), rd(f"{tools[b][1]}/{s}.wav")
        m = min(len(p), len(q)); e = ((p[:m] - q[:m]) ** 2).sum()
        txt = "same file" if e == 0 else f"{10 * np.log10(max((q[:m] ** 2).sum(), 1e-30) / e):.1f}"
        row.append(txt + ("" if len(p) == len(q) else f" (lengths {len(p)}, {len(q)})"))
    put(f"| {tools[a][2]} vs {tools[b][2]} | " + " | ".join(row) + " |")
put()
put("demucs-mlx runs its default half-precision attention, as the engine does, so its stems differ from ail-llm's by that.")
bad = [r["name"] for v in got.values() for r in v if r["note"]]

# Where the GPU path's time goes. The comparison above is already written if this part fails.
def split():
    cmd = ail + ["-o", "ail-split", "--gpu"]
    r = run("split-1", cmd, "ail-split", {"DM_GPU_TIME": "1"})
    keys = ("stft", "wave", "write", "run", "device", "read", "istft")
    segs = [list(map(int, m)) for m in re.findall("demucs-gpu-time us: " + " ".join(k + r" (\d+)" for k in keys), r["text"])]
    if r["note"] or not segs or not r["split"]:
        put(f"Time split: no result ({r['note'] or 'no timing lines: a build before PR 509 1524bfd?'})."); return False
    t = {k: sum(x[i] for x in segs) / 1e6 for i, k in enumerate(keys)}
    put(); put("## Where the --gpu time goes"); put()
    put(f"Same job list as a normal run, one command buffer a segment, {len(segs)} segments, {r['split']:.1f} s splitting. Device time is the command buffers' own start to end.")
    put(); put("| part | s | share |"); put("|---|---|---|")
    def row(k, v): put(f"| {k} | {v:.2f} | {100 * v / r['split']:.0f}% |")
    if t["device"] <= 0:
        put("The device reported no times."); return False
    row("GPU running", t["device"]); row("GPU idle, all of it", r["split"] - t["device"])
    if t["run"] < t["device"]:  # PR 552: the CPU works while the GPU runs, so its parts are not GPU idle time
        row("CPU waiting for the GPU", t["run"])
        for k, n in (("stft", "STFT and its normalization"), ("wave", "waveform input"), ("write", "writing the inputs"), ("read", "reading the outputs"), ("istft", "inverse STFT")): row("CPU, beside the GPU: " + n, t[k])
    else:
        row("idle: STFT and its normalization", t["stft"]); row("idle: waveform input", t["wave"]); row("idle: writing the inputs", t["write"])
        row("idle: encoding, starting and waking up", t["run"] - t["device"]); row("idle: reading the outputs", t["read"]); row("idle: inverse STFT", t["istft"])
        row("idle: between segments (cutting, cross-fading, memory)", r["split"] - sum(t[k] for k in keys if k != "device"))

    r = run("split-2", cmd, "ail-split", {"DM_GPU_TIME": "2"})
    ns, jobs = {}, {}
    for us, n, tag in re.findall(r"demucs-gpu-stage (\d+) us (\d+) jobs: (.+)", r["text"]):
        ns[tag] = ns.get(tag, 0) + int(us) / 1e6; jobs[tag] = jobs.get(tag, 0) + int(n)
    total = sum(ns.values())
    if r["note"] or total <= 0:
        put(); put(f"Split by kind: no result ({r['note'] or 'no device times'})."); return False
    kinds = [("spectrogram: 2-D convolutions (8x1 and 3x3)", lambda g: g == "spec 2-D conv"),
        ("spectrogram: transposed convolutions", lambda g: g == "spec transposed conv"),
        ("spectrogram: 1x3 convolutions of the residual branches", lambda g: g == "spec 1-D conv"),
        ("spectrogram: 1x1 products", lambda g: g == "spec 1x1 product"),
        ("spectrogram: norms, GLU, adds", lambda g: g.startswith("spec ")),
        ("waveform: 1-D convolutions", lambda g: g == "wave 1-D conv"),
        ("waveform: transposed convolutions", lambda g: g == "wave transposed conv"),
        ("waveform: 1x1 products", lambda g: g == "wave 1x1 product"),
        ("waveform: norms, GLU, adds", lambda g: g.startswith("wave ")),
        ("transformer: attention products", lambda g: g == "tr attention product"),
        ("transformer: linear layers", lambda g: g == "tr 1x1 product"),
        ("transformer: softmax, norms, adds", lambda g: g.startswith("tr "))]
    acc = [0.0] * len(kinds)
    for tag, v in ns.items():
        g = tag.split("|")[0]
        i = next((i for i, k in enumerate(kinds) if k[1](g)), None)
        if i is None: put(f"unknown label {g}"); return False
        acc[i] += v
    put(); put(f"By kind of job. For this run each kind was submitted on its own, which adds overhead: the device time adds up to {total:.1f} s against {t['device']:.1f} s above, so read the shares.")
    put(); put("| kind | device s | share of device time |"); put("|---|---|---|")
    for (k, _), v in zip(kinds, acc): put(f"| {k} | {v:.2f} | {100 * v / total:.1f}% |")
    p = sum(v for k, v in ns.items() if "|" in k)
    put(f"| all products together (our one kernel, dmg_conv) | {p:.2f} | {100 * p / total:.1f}% |")
    put(); put("The three slowest convolutions (input height x width x channels; time a segment):"); put()
    for tag, v in sorted(((k, v) for k, v in ns.items() if "conv|" in k), key=lambda x: -x[1])[:3]:
        g, d = tag.split("|"); m = re.match(r"in (\S+), (\d+) heads, (.*)", d)
        what = f"{int(m[2]) // 4} filters, kernel 8, stride 4 (run as a product of {m[2]} heads over two input steps)" if "transposed" in g else f"{m[2]} filters, {m[3]}"
        put(f"- {g}: input {m[1]}, {what}: {1000 * v / len(segs):.1f} ms in {jobs[tag] / len(segs):g} job(s), {100 * v / total:.1f}%")
    return True

if E.get("SPLIT", "1") != "0" and "gpu" in ok:
    try:
        if not split(): bad.append("split")
    except Exception as e:
        put(f"Time split failed: {e!r}"); bad.append("split")
put()
put(f"Load at the end {os.getloadavg()[0]:.1f}. " + (f"NOT CLEAN: {', '.join(bad)}." if bad else "All runs finished."))
sys.exit(1 if bad else 0)
PYEOF
rc=0; "$PY" job.py || rc=$?
log "result: $(ls -t "$W"/result-*.md | head -1)"
exit $rc
