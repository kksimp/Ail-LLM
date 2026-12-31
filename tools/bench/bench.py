#!/usr/bin/env python3
# Races ail-llm against llama.cpp on one prompt, greedy, from a cold process start each time,
# on any host (Windows included; tools/bench/bench.sh is the macOS and Linux form with mlx-lm).
#
#   .\run.ps1 bench MODEL [N_TOKENS] [PROMPT_FILE]
#   python3 tools/bench/bench.py --bin build/ail-llm MODEL [N_TOKENS] [PROMPT_FILE]
#
# MODEL is what ail-llm runs: an MLX model directory or a .gguf file.
# By environment:
#   GGUF=path\to\model.gguf, and either LLAMA_BUILDS="cpu=PATH;vulkan=PATH;cuda=PATH" (llama-completion or
#   llama-cli of each llama.cpp build; cpu runs -ngl 0, the others -ngl 99) or LLAMA_CLI=PATH with
#   LLAMA_NGL="0 99" (the offload settings to run, default 0 = CPU then 99)
#   REPS=3             runs per engine (the median is reported)
#   AIL_LLM_ARGS="--act 8"   extra ail-llm flags (a second ail-llm row is not made; run again)
# Writes results/bench-HOST-DATE.md and prints it.
import datetime, os, platform, re, socket, statistics, subprocess, sys, time

# The exact mode where a run names none (src/llm/auto.ail).
os.environ.setdefault("AIL_LLM_AUTO", "0")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
WIN = os.name == "nt"


def peak_mb_win(proc):
    import ctypes
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

    c = PMC()
    c.cb = ctypes.sizeof(PMC)
    fn = ctypes.windll.psapi.GetProcessMemoryInfo
    fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    if fn(wintypes.HANDLE(int(proc._handle)), ctypes.byref(c), c.cb):
        return c.PeakWorkingSetSize // (1024 * 1024)
    return None


def timed(log, cmd):
    """Runs cmd with stdout to log and stderr to log.err; returns (wall ms, peak MB)."""
    t0 = time.monotonic()
    with open(log, "wb") as out, open(log + ".err", "wb") as err:
        p = subprocess.Popen(cmd, stdout=out, stderr=err)
        if WIN:
            p.wait()  # the handle stays open until p is collected, so the counters can still be read
            mb = peak_mb_win(p)
        else:
            import resource
            _, status, ru = os.wait4(p.pid, 0)
            p.returncode = os.waitstatus_to_exitcode(status)
            mb = ru.ru_maxrss // (1024 * 1024) if sys.platform == "darwin" else ru.ru_maxrss // 1024
    wall = int((time.monotonic() - t0) * 1000)
    if p.returncode != 0:
        sys.stderr.write(open(log + ".err", encoding="utf-8", errors="replace").read())
        sys.exit(f"{cmd[0]} exited with {p.returncode}")
    return wall, mb


def med(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "-"
    m = statistics.median_low(xs)
    return f"{m:.1f}" if isinstance(m, float) else str(m)


def num(pat, text, last=False):
    ms = re.findall(pat, text, re.M)
    if not ms:
        return None
    return float(ms[-1] if last else ms[0])


def main():
    args = sys.argv[1:]
    exe = os.path.join("build", "ail-llm.exe" if WIN else "ail-llm")
    if args[:1] == ["--bin"]:
        exe, args = args[1], args[2:]
    if not args:
        sys.exit("usage: bench.py [--bin EXE] MODEL [N_TOKENS] [PROMPT_FILE]")
    model = args[0]
    n = int(args[1]) if len(args) > 1 else 64
    prompt_file = args[2] if len(args) > 2 else "tools/bench/prompt.txt"
    reps = int(os.environ.get("REPS", "3"))
    prompt = open(prompt_file, encoding="utf-8").read().replace("\r\n", "\n").rstrip("\n")
    extra = os.environ.get("AIL_LLM_ARGS", "").split()
    os.makedirs("results", exist_ok=True)
    os.makedirs("build/bench", exist_ok=True)
    rows = []

    # ail-llm: its stderr line has load, prompt tok/s, first token ms, generated tok/s.
    w, m, pp, ft, tg = [], [], [], [], []
    for _ in range(reps):
        wall, mb = timed("build/bench/ail.out", [exe, model, prompt, "-n", str(n), "--quiet"] + extra)
        e = open("build/bench/ail.out.err", encoding="utf-8", errors="replace").read()
        w.append(wall); m.append(mb)
        pp.append(num(r"tok in \d+ ms \(([0-9.]+) tok/s\) \| first", e))
        ft.append(num(r"first token at (\d+) ms", e))
        tg.append(num(r"generated \d+ tok in \d+ ms \(([0-9.]+) tok/s\)", e))
    gpu = "accel" in os.path.basename(exe) or any(a.startswith("--gpu") for a in extra)
    label = "ail-llm (" + ("GPU" if gpu else "CPU") + ", pure AIL" + (", --accel build" if "accel" in os.path.basename(exe) else "") + \
        (", " + " ".join(extra) if extra else "") + (", " + os.environ["AIL_GPU"] if gpu and os.environ.get("AIL_GPU") else "") + ")"
    rows.append((label, med(w), med(ft), med(pp), med(tg), med(m)))

    # llama.cpp builds: LLAMA_BUILDS="cpu=PATH;vulkan=PATH;cuda=PATH" (each a llama-completion or llama-cli),
    # the CPU one run with -ngl 0 and the others with -ngl 99; or LLAMA_CLI=PATH with LLAMA_NGL (default "0 99").
    gguf = os.environ.get("GGUF")
    runs = []
    if os.environ.get("LLAMA_BUILDS"):
        for part in os.environ["LLAMA_BUILDS"].split(";"):
            if "=" in part:
                name, path = part.split("=", 1)
                runs.append((name.strip(), path.strip(), "0" if name.strip() == "cpu" else "99"))
    elif os.environ.get("LLAMA_CLI"):
        for ngl in os.environ.get("LLAMA_NGL", "0 99").split():
            runs.append(("CPU" if ngl == "0" else "GPU, -ngl " + ngl, os.environ["LLAMA_CLI"], ngl))
    if not gguf and model.endswith(".gguf"):
        gguf = model
    if runs and not gguf:
        print("bench: no GGUF file for llama.cpp (set GGUF); its rows are left out", file=sys.stderr)
        runs = []
    for name, cli, ngl in runs:
        cnv = [] if os.path.basename(cli).startswith("llama-completion") else ["-no-cnv"]
        w, m, pp, ft, tg = [], [], [], [], []
        for _ in range(reps):
            wall, mb = timed("build/bench/llama.out", [cli, "-m", gguf, "-p", prompt, "-n", str(n), "--temp", "0",
                                                       "-ngl", ngl, "--no-warmup"] + cnv)
            e = open("build/bench/llama.out.err", encoding="utf-8", errors="replace").read()
            w.append(wall); m.append(mb)
            pp.append(num(r"prompt eval time = +[0-9.]+ ms .* ([0-9.]+) tokens per second", e))
            ld = num(r"load time = +([0-9.]+) ms", e) or 0
            pe = num(r"prompt eval time = +([0-9.]+) ms", e) or 0
            ft.append(int(ld + pe))
            tg.append(num(r"^.* eval time = .* ([0-9.]+) tokens per second", e, last=True))
        rows.append((f"llama.cpp ({name}, C++)", med(w), "~" + med(ft), med(pp), med(tg), med(m)))

    host = socket.gethostname().split(".")[0]
    stamp = datetime.date.today().isoformat()
    path = f"results/bench-{host}-{stamp}.md"
    cpu = platform.processor() or platform.machine()
    if WIN:
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            cpu = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    elif os.path.exists("/proc/cpuinfo"):
        cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), cpu)
    mname = os.path.basename(model.rstrip("/\\"))
    lines = [f"# Benchmark {host} {stamp}", "",
             f"{cpu}, {os.cpu_count()} logical cores, {platform.system()} {platform.release()}. "
             f"ail-llm model: {mname}" + (f"; llama.cpp model: {os.path.basename(gguf)}" if runs else "") + ".",
             f"Prompt: {prompt_file}, {n} new tokens, greedy, median of {reps} cold runs.", "",
             "| Engine | Whole run (ms) | First token (ms) | Prompt (tok/s) | Generate (tok/s) | Peak memory (MB) |",
             "|---|---|---|---|---|---|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    lines += ["", "Whole run is process start to exit. First token for ail-llm is measured inside the run;",
              "for llama.cpp it is load plus prompt time from its own log (marked ~). Peak memory is the peak working set (Windows) or max RSS."]
    text = "\n".join(lines) + "\n"
    open(path, "w", encoding="utf-8", newline="").write(text)
    print(text)


main()
