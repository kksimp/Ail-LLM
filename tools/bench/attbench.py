#!/usr/bin/env python3
# The single-precision CPU attention (AIL_LLM_CPU_ATT=f32) against the exact one (AIL_LLM_CPU_ATT=exact): prompt
# speed at about 1,000 and 4,500 tokens, alternating the two modes in fresh processes, with the
# processor time of each run, and whether the greedy tokens after the prompt are the same.
#
#   ./run.sh attbench MODEL [ROUNDS]        macOS and Linux
#   .\run.ps1 attbench MODEL [ROUNDS]       Windows
#   python3 tools/bench/attbench.py --bin build/ail-llm MODEL [ROUNDS]
#
# MODEL is a GGUF file or an MLX model directory. The prompts are this repository's sources (no
# download), cut to the token counts with the model's tokenizer. By environment: ATT_SIZES="1000 4500",
# AIL_LLM_ARGS (default "--act 8"), ATT_N (tokens generated after the prompt, default 16).
# Writes results/attbench-HOST-DATE.md and prints it.
import datetime, glob, os, platform, re, socket, statistics, subprocess, sys, time

# The exact mode where a run names none (src/llm/auto.ail).
os.environ.setdefault("AIL_LLM_AUTO", "0")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
WIN = os.name == "nt"


def cpu_seconds_win(proc):
    import ctypes
    from ctypes import wintypes

    ft = [wintypes.FILETIME() for _ in range(4)]
    k = ctypes.windll.kernel32
    if not k.GetProcessTimes(wintypes.HANDLE(int(proc._handle)), *[ctypes.byref(f) for f in ft]):
        return None
    t = lambda f: (f.dwHighDateTime << 32 | f.dwLowDateTime) / 1e7
    return t(ft[2]) + t(ft[3])


def run(cmd, env, log):
    """Runs cmd, stdout to log and stderr to log.err; returns (wall s, processor s, stderr text)."""
    t0 = time.monotonic()
    with open(log, "wb") as out, open(log + ".err", "wb") as err:
        p = subprocess.Popen(cmd, stdout=out, stderr=err, env=env)
        if WIN:
            p.wait()
            cpu = cpu_seconds_win(p)
        else:
            _, status, ru = os.wait4(p.pid, 0)
            p.returncode = os.waitstatus_to_exitcode(status)
            cpu = ru.ru_utime + ru.ru_stime
    wall = time.monotonic() - t0
    text = open(log + ".err", encoding="utf-8", errors="replace").read()
    if p.returncode != 0:
        sys.stderr.write(text)
        sys.exit(f"{cmd[0]} exited with {p.returncode}")
    return wall, cpu, text


def source_text():
    parts = []
    for f in sorted(glob.glob("src/llm/*.ail")) + sorted(glob.glob("docs/*.md")):
        parts.append(open(f, encoding="utf-8", errors="replace").read())
    return "\n".join(parts)


def count_tokens(exe, model, text, path):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    out = subprocess.run([exe, "tokenize", model, path], capture_output=True, text=True, check=True).stdout
    return len(out.split())


def prompt_of(exe, model, text, want, path):
    """A prefix of `text` of about `want` tokens, written to `path`."""
    n = want * 3
    for _ in range(4):
        got = count_tokens(exe, model, text[:n], path)
        if abs(got - want) <= want // 50:
            break
        n = max(1, int(n * want / max(got, 1)))
    return got


def ids_of(text):
    m = re.search(r"^ids (.*)$", text, re.M)
    return m.group(1).split() if m else []


def main():
    args = sys.argv[1:]
    exe = os.path.join("build", "ail-llm.exe" if WIN else "ail-llm")
    if args[:1] == ["--bin"]:
        exe, args = args[1], args[2:]
    if not args:
        sys.exit("usage: attbench.py [--bin EXE] MODEL [ROUNDS]")
    model = args[0]
    rounds = int(args[1]) if len(args) > 1 else 2
    sizes = [int(s) for s in os.environ.get("ATT_SIZES", "1000 4500").split()]
    extra = os.environ.get("AIL_LLM_ARGS", "--act 8").split()
    n = os.environ.get("ATT_N", "16")
    os.makedirs("build/attbench", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    text = source_text()
    prompts = {}
    for s in sizes:
        path = f"build/attbench/p{s}.txt"
        prompts[s] = (path, prompt_of(exe, model, text, s, path))
    runs = {}
    for r in range(rounds):
        for s in sizes:
            for mode in ("exact", "f32"):
                env = dict(os.environ)
                env["AIL_LLM_CPU_ATT"] = mode
                env["AIL_LLM_TIME_PROMPT"] = "1"
                cmd = [exe, model, "--prompt-file", prompts[s][0], "-n", n] + extra
                wall, cpu, e = run(cmd, env, f"build/attbench/{s}-{mode}-{r}.out")
                m = re.search(r"prompt (\d+) tok in (\d+) ms \(([0-9.]+) tok/s\)", e)
                att = re.search(r"attention (\d+)", e)
                row = dict(tok=int(m.group(1)), ms=int(m.group(2)), tps=float(m.group(3)), cpu=cpu, wall=wall,
                           att=int(att.group(1)) if att else None, ids=ids_of(e))
                runs.setdefault((s, mode), []).append(row)
                print(f"round {r + 1} {s} {mode}: {row['tok']} tokens {row['tps']:.1f} tok/s, attention {row['att']} ms, "
                      f"{cpu:.1f} s processor", file=sys.stderr, flush=True)
    host = socket.gethostname()
    lines = [f"# CPU prompt attention, exact against f32 ({host}, {platform.machine()}, "
             f"{datetime.date.today().isoformat()})", "",
             f"`{os.path.basename(exe)} MODEL --prompt-file P -n {n} {' '.join(extra)}`, {rounds} rounds alternating "
             "(medians; the processor time is user plus system of the whole run).", "",
             "| prompt tokens | mode | prompt tok/s | attention ms | processor s | greedy tokens |",
             "|---|---|---|---|---|---|"]
    for s in sizes:
        base = runs[(s, "exact")]
        for mode in ("exact", "f32"):
            rs = runs[(s, mode)]
            same = "-"
            if mode == "f32":
                a, b = base[0]["ids"], rs[0]["ids"]
                k = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), None)
                same = "same" if k is None and len(a) == len(b) else f"differ from token {k + 1 if k is not None else min(len(a), len(b)) + 1}"
            lines.append(f"| {rs[0]['tok']} | {mode} | {statistics.median([x['tps'] for x in rs]):.1f} | "
                         f"{statistics.median([x['att'] or 0 for x in rs]):.0f} | "
                         f"{statistics.median([x['cpu'] or 0 for x in rs]):.1f} | {same} |")
    report = "\n".join(lines) + "\n"
    out = f"results/attbench-{host}-{datetime.date.today().isoformat()}.md"
    with open(out, "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    print(f"written to {out}", file=sys.stderr)


main()
