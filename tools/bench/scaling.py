#!/usr/bin/env python3
# Decode speed by thread count, ail-llm against llama.cpp on the CPU, and where ail-llm's step goes at each count.
#
#   ./run.sh scaling MODEL.gguf [N] [--threads 1,2,4,12] [--reps R] [--quick]      (macOS, Linux)
#   .\run.ps1 scaling [MODEL.gguf] [N] [--threads ...] [--reps R] [--quick]        (Windows; bench-setup's file by default)
#   python3 tools/bench/scaling.py --bin build/ail-llm MODEL.gguf [N] [...]
#
# For each thread count T: ail-llm decode tok/s (greedy, N new tokens after tools/bench/chat-prompt.txt as a chat,
# drafts off) with AIL_THREADS=T in its default mode, `--act 8` and `--act 8 --q6 fast`; llama.cpp's `llama-bench -t T
# -ngl 0 -p 0 -n N`; and `ail-llm stages MODEL --act 8` (one step timed by stage). At the largest count it also runs
# `--act 8` with the task shapes and pool settings that change only the time (AIL_THREADS at the physical cores,
# AIL_PAR_CLASSES=1, AIL_LLM_TASKS=0 and 64, AIL_LLM_FUSE=0) and with AIL_ROWS4=0 (the path before the fused kernels).
# Every setting gives the same tokens: the ids of each run are hashed and a differing hash is marked.
# llama.cpp: LLAMA_BENCH=path to llama-bench (else the one .\run.ps1 bench-setup fetched, or llama-bench on PATH).
# Writes build/bench/scaling-HOST-DATE.md and prints it. Nothing else heavy should run meanwhile.
import datetime, hashlib, json, os, platform, re, shutil, socket, statistics, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
WIN = os.name == "nt"


def usage():
    sys.exit("usage: scaling.py --bin EXE MODEL.gguf [N] [--threads 1,2,4] [--reps R] [--quick]")


args = sys.argv[1:]
exe, model, n, reps, quick, threads = None, None, 128, 2, False, None
i = 0
while i < len(args):
    a = args[i]
    if a == "--bin":
        exe = args[i + 1]; i += 2
    elif a == "--threads":
        threads = [int(t) for t in args[i + 1].split(",")]; i += 2
    elif a == "--reps":
        reps = int(args[i + 1]); i += 2
    elif a == "--quick":
        quick = True; i += 1
    elif model is None:
        model = a; i += 1
    elif re.fullmatch(r"\d+", a):
        n = int(a); i += 1
    else:
        usage()
if not exe or not model:
    usage()

logical = os.cpu_count() or 1


def physical_cores():
    """Physical cores where the OS says (Linux sysfs, macOS sysctl, Windows wmic or CIM); else the logical count."""
    try:
        if sys.platform == "darwin":
            return int(subprocess.run(["sysctl", "-n", "hw.physicalcpu"], capture_output=True, text=True).stdout)
        if WIN:
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum"],
                                 capture_output=True, text=True).stdout
            return int(out.strip())
        cores = set()
        base = "/sys/devices/system/cpu"
        for d in os.listdir(base):
            p = os.path.join(base, d, "topology", "thread_siblings_list")
            if re.fullmatch(r"cpu\d+", d) and os.path.exists(p):
                cores.add(open(p).read().strip())
        if cores:
            return len(cores)
    except (OSError, ValueError):
        pass
    return logical


phys = physical_cores()
if threads is None:
    threads = sorted({t for t in [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64] if t <= logical} | {phys, logical})
if quick:
    threads = sorted({1, phys, logical})
top = max(threads)

prompt = open("tools/bench/chat-prompt.txt", encoding="utf-8").read().strip()
os.makedirs("build/bench", exist_ok=True)


def llama_bench():
    p = os.environ.get("LLAMA_BENCH")
    if p:
        return p
    deps = os.path.join("build", "bench-deps", "llama-cpu")
    if os.path.isdir(deps):
        for r, _d, fs in os.walk(deps):
            for f in fs:
                if f in ("llama-bench.exe", "llama-bench"):
                    return os.path.join(r, f)
    return shutil.which("llama-bench")


def ail_run(t, flags, env_extra):
    env = dict(os.environ)
    env["AIL_THREADS"] = str(t)
    env.update(env_extra)
    r = subprocess.run([exe, model, prompt, "--chat", "-n", str(n), "--no-lookup"] + flags,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    err = r.stdout + r.stderr
    m = re.search(r"generated \d+ tok in \d+ ms \(([0-9.]+) tok/s\)", err)
    ids = re.search(r"^ids (.*)$", err, re.M)
    if r.returncode != 0 or not m:
        sys.stderr.write(err[-2000:])
        return None, None
    return float(m.group(1)), hashlib.sha1((ids.group(1) if ids else "").encode()).hexdigest()[:8]


def ail_median(t, flags, env_extra):
    vals, hs = [], set()
    for _ in range(reps):
        v, h = ail_run(t, flags, env_extra)
        if v is not None:
            vals.append(v)
            hs.add(h)
    return (statistics.median(vals) if vals else None), hs


def llama_median(lb, t):
    if not lb:
        return None
    r = subprocess.run([lb, "-m", model, "-ngl", "0", "-p", "0", "-n", str(n), "-t", str(t), "-r", str(reps),
                        "-o", "json"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    try:
        js = json.loads(r.stdout)
        return float(js[0]["avg_ts"])
    except (ValueError, KeyError, IndexError):
        sys.stderr.write(r.stdout[-1000:] + r.stderr[-1000:])
        return None


def stages(t):
    env = dict(os.environ)
    env["AIL_THREADS"] = str(t)
    r = subprocess.run([exe, "stages", model, "--act", "8", "9"], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    return (r.stdout + r.stderr).strip().splitlines()


def fmt(v):
    return "-" if v is None else f"{v:.2f}"


modes = [("default", []), ("--act 8", ["--act", "8"]), ("--act 8 --q6 fast", ["--act", "8", "--q6", "fast"])]
lb = llama_bench()
want = {}
rows = []
for t in threads:
    cells = []
    for name, flags in modes:
        v, hs = ail_median(t, flags, {})
        if len(hs) == 1:
            h = hs.pop()
            same = want.setdefault(name, h) == h
        else:
            same = len(hs) == 0
        cells.append(fmt(v) + ("" if same else " (tokens differ!)"))
    rows.append(f"| {t} | " + " | ".join(cells) + f" | {fmt(llama_median(lb, t))} |")
    print(rows[-1], flush=True)

variants = [
    ("physical cores", {"AIL_THREADS": str(phys)}),
    ("AIL_PAR_CLASSES=1", {"AIL_PAR_CLASSES": "1"}),
    ("AIL_LLM_TASKS=0 (128 rows a task)", {"AIL_LLM_TASKS": "0"}),
    ("AIL_LLM_TASKS=64", {"AIL_LLM_TASKS": "64"}),
    ("AIL_LLM_FUSE=0", {"AIL_LLM_FUSE": "0"}),
    ("AIL_ROWS4=0 (before the fused kernels)", {"AIL_ROWS4": "0"}),
]
vrows = []
base, bh = ail_median(top, ["--act", "8"], {})
vrows.append(f"| as is | {fmt(base)} |")
for name, e in variants:
    v, hs = ail_median(top, ["--act", "8"], e)
    mark = "" if hs <= bh or not hs else " (tokens differ!)"
    vrows.append(f"| {name} | {fmt(v)}{mark} |")
    print(vrows[-1], flush=True)

st = {}
for t in sorted({1, phys, top}):
    st[t] = stages(t)

host = socket.gethostname()
date = datetime.date.today().isoformat()
lines = [
    f"# Decode by thread count: {host}, {date}",
    "",
    f"{platform.platform()}, {platform.processor() or platform.machine()}, {logical} logical and {phys} physical cores.",
    f"Model {os.path.basename(model)}, {n} new tokens after tools/bench/chat-prompt.txt as a chat, greedy, drafts off;"
    f" median of {reps}. AIL_VNNI={os.environ.get('AIL_VNNI', '(unset)')}. llama.cpp: {lb or 'not found'}.",
    "",
    "| threads | ail-llm default | --act 8 | --act 8 --q6 fast | llama.cpp |",
    "|---|---|---|---|---|",
] + rows + [
    "",
    f"`--act 8` at {top} threads with settings that change only the time:",
    "",
    "| setting | tok/s |",
    "|---|---|",
] + vrows + [""]
for t, ls in st.items():
    lines += [f"`ail-llm stages --act 8` at {t} threads:", "", "```"] + ls + ["```", ""]
out = f"build/bench/scaling-{host}-{date}.md"
open(out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
print(f"written to {out}")
