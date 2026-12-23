#!/usr/bin/env python3
"""ail-llm's whole-token GPU path (--gpu-token stdh) against llama.cpp's GPU build, on models that PR 618 adds.
Called by run.ps1 (RTX 3070) and run.sh (M2); it needs only Python 3.9 and its standard library.
  gpurace.py fetch --models DIR
  gpurace.py race --models DIR --work DIR --ours EXE --llama-bench EXE [--reps 5] [-n 128] [--device cuda]
For each model: first the tokens on the GPU against the CPU's, then prompt and generation speed, ours and llama.cpp's
in turn, the order swapped each round, medians. A run that did not use the GPU, on either side, is reported and never
counted. Writes gpu-breadth-STAMP.md and .log in --work."""
import argparse, csv, glob, hashlib, io, os, platform, re, shutil, statistics, subprocess, sys, time, urllib.request

HF = "https://huggingface.co/"
MODELS = [  # label, file, size, sha256, repo
    ("dense, Q4_K_M: Pythia 1.4B (GPT-NeoX)", "pythia-1.4b.Q4_K_M.gguf", 915949472, "ad26d0f61a3fe2ad33abfc0ae115b4178baaed03bde4fa70c7a74c46e98e9d60", "mradermacher/pythia-1.4b-GGUF"),
    ("dense, Q8_0: Pythia 1.4B (GPT-NeoX)", "pythia-1.4b.Q8_0.gguf", 1506738080, "faec2862cd322e74959ba9e20a0134a350e314f057a2152dde1fb12aa7588a53", "mradermacher/pythia-1.4b-GGUF"),
    ("mixture, Q4_K_M: Granite 3.1 1B A400M", "granite-3.1-1b-a400m-instruct-Q4_K_M.gguf", 821847360, "3a2ec1c2a78cb29d901e29bbf5162dcd03381e13803d2cbdcff838d4d08142eb", "bartowski/granite-3.1-1b-a400m-instruct-GGUF"),
]
HERE = os.path.dirname(os.path.abspath(__file__))
SHORT = "The history of the steam engine began in the first century, when a Greek engineer described a ball that turned"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 22)
            if not b:
                return h.hexdigest()
            h.update(b)


def fetch(models):
    os.makedirs(models, exist_ok=True)
    need = sum(m[2] for m in MODELS if not os.path.exists(os.path.join(models, m[1])))
    free = shutil.disk_usage(models).free
    if need and free - need < 10 * 2**30:
        sys.exit(f"STOP: {free / 2**30:.1f} GB free, {need / 2**30:.1f} GB to fetch, and 10 GB have to stay free")
    for _, name, size, sha, repo in MODELS:
        path = os.path.join(models, name)
        if not os.path.exists(path):
            print(f"fetching {name} ({size / 2**20:.0f} MB)", flush=True)
            with urllib.request.urlopen(f"{HF}{repo}/resolve/main/{name}") as r, open(path + ".part", "wb") as f:
                shutil.copyfileobj(r, f, 1 << 22)
            os.replace(path + ".part", path)
        if os.path.getsize(path) != size or sha256(path) != sha:
            sys.exit(f"STOP: {path} is not the expected file (sha256)")
        print(f"ready: {path}", flush=True)


class Race:
    def __init__(self, a):
        self.a = a
        stamp = time.strftime("%Y%m%d-%H%M")
        os.makedirs(a.work, exist_ok=True)
        self.md = os.path.join(a.work, f"gpu-breadth-{stamp}.md")
        self.log = os.path.join(a.work, f"gpu-breadth-{stamp}.log")

    def put(self, s=""):
        print(s, flush=True)
        with open(self.md, "a", encoding="utf-8") as f:
            f.write(s + "\n")

    def run(self, cmd, env=None):
        e = dict(os.environ)
        for k in ("AIL_LLM_GPU_PREFILL", "AIL_LLM_GPU_CTX", "AIL_THREADS"):
            if not self.a.keep_env:
                e.pop(k, None)
        e.update(env or {})
        try:
            p = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=e, timeout=self.a.timeout)
            out, err, rc = p.stdout, p.stderr, p.returncode
        except subprocess.TimeoutExpired as x:
            out, err, rc = x.stdout or b"", x.stderr or b"", "timeout"
        out, err = out.decode("utf-8", "replace"), err.decode("utf-8", "replace")
        with open(self.log, "a", encoding="utf-8") as f:
            f.write(f"$ {' '.join(cmd)}\nrc={rc}\n{out}\n{err}\n")
        return out, err, rc

    def ours(self, model, n, gpu, prompt_file=None, device=None):
        cmd = [self.a.ours, model] + (["--prompt-file", prompt_file] if prompt_file else [SHORT]) + ["-n", str(n), "--no-lookup"]
        env = {"AIL_LLM_IGNORE_EOS": "1"}
        if gpu:
            cmd += ["--gpu-token", "stdh"]
            if device:
                env["AIL_GPU"] = device
        _, err, rc = self.run(cmd, env)
        r = {"rc": rc, "ids": [], "on": False, "why": "", "dev": ""}
        m = re.search(r"^ids ([0-9 ]+)", err, re.M)
        r["ids"] = [int(x) for x in m.group(1).split()] if m else []
        m = re.search(r"prompt (\d+) tok in \d+ ms \(([0-9.]+) tok/s\).*generated (\d+) tok in \d+ ms \(([0-9.]+) tok/s\)(.*)", err)
        if m:
            r.update(np=int(m.group(1)), pp=float(m.group(2)), ng=int(m.group(3)), tg=float(m.group(4)), on="f32 token" in m.group(5))
        m = re.search(r"--gpu-token stdh on ([^:]+)", err)
        r["dev"] = m.group(1).strip() if m else ""
        if (gpu and not r["on"]) or rc != 0 or not m and gpu:
            said = [l for l in err.splitlines() if re.search(r"gpu|error|trap|not on", l, re.I)]
            r["why"] = (said or err.splitlines()[-1:] or ["no output"])[0][:300]
        return r

    def llama(self, model, np, n):
        res = {}
        for key, args in (("pp", ["-p", str(np), "-n", "0"]), ("tg", ["-p", "0", "-n", str(n), "-d", str(np)])):
            out, err, rc = self.run([self.a.llama_bench, "-m", model, "-ngl", "99", "-r", "1", "-o", "csv"] + args)
            rows = list(csv.DictReader(io.StringIO(out)))
            if rc != 0 or not rows:
                return {"why": (err.strip().splitlines() or ["no output"])[-1][:300]}
            back = rows[-1].get("backends", "")
            if not self.a.keep_env and not re.search(r"cuda|metal|mtl|vulkan", back, re.I):
                return {"why": f"this llama-bench ran on {back!r}, not on a GPU"}
            res[key] = float(rows[-1]["avg_ts"])
            res["what"] = f"{rows[-1].get('build_commit', '?')} b{rows[-1].get('build_number', '?')}, {back}, {rows[-1].get('gpu_info', '')}"
        return res

    def busy(self):
        """Why the machine is not quiet now, or ''."""
        if platform.system() == "Darwin":
            if subprocess.run(["pgrep", "-x", "Discord"], stdout=subprocess.DEVNULL).returncode == 0:
                return "Discord is open"
            load = os.getloadavg()[0]
            return f"load {load:.1f}" if load >= 3 else ""
        smi = shutil.which("nvidia-smi")
        if smi:
            for _ in range(5):
                o = subprocess.run([smi, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], stdout=subprocess.PIPE).stdout.decode()
                u = re.findall(r"\d+", o)
                if u and int(u[0]) >= 15:
                    return f"the GPU is {u[0]}% busy"
                time.sleep(1)
        return ""

    def quiet(self):
        t = time.time()
        while not self.a.no_wait:
            why = self.busy()
            if not why:
                return
            if time.time() - t > 45 * 60:
                self.put(f"\nSTOPPED: {why} for 45 minutes.")
                sys.exit(1)
            print(f"waiting: {why}", flush=True)
            time.sleep(30)

    def race(self):
        a = self.a
        self.put(f"# GPU breadth (Ail-LLM PR 618) on {platform.node()}, {time.strftime('%Y-%m-%d %H:%M')}")
        self.put(f"\nail-llm {sha256(a.ours)[:12]}, `--gpu-token stdh --no-lookup`; llama-bench `-ngl 99`. {a.reps} rounds, both sides in turn, order swapped each round; medians. Generation: {a.n} tokens after the prompt (llama-bench `-d`).")
        prompt = os.path.join(HERE, "prompt.txt")
        bad = 0
        for label, name, *_ in MODELS:
            if a.only and not re.search(a.only, name, re.I):
                continue
            model = os.path.join(a.models, name)
            self.put(f"\n## {label}\n")
            if not os.path.exists(model):
                self.put(f"SKIPPED: {model} is missing (fetch first)")
                bad += 1
                continue
            cpu = self.ours(model, 48, False)
            usable = True
            for dev in a.device.split(",") if a.device else [None]:
                g = self.ours(model, 48, True, None, dev)
                tag = dev or "default device"
                if not g["on"]:
                    self.put(f"- {tag}: NOT ON THE GPU: {g['why']}")
                    bad += 1
                    usable = usable and dev != (a.device.split(",")[0] if a.device else None)
                    continue
                k = 0
                while k < min(len(cpu["ids"]), len(g["ids"])) and cpu["ids"][k] == g["ids"][k]:
                    k += 1
                full = k == len(cpu["ids"]) == len(g["ids"]) and k > 0
                self.put(f"- {tag} ({g['dev']}): " + (f"all {k} greedy tokens are the CPU's" if full else f"tokens part from the CPU's after {k} of {len(cpu['ids'])}"))
            if not usable:
                continue
            first = a.device.split(",")[0] if a.device else None
            self.quiet()
            warm = self.ours(model, 8, True, prompt, first)
            if not warm["on"]:
                self.put(f"- long prompt: NOT ON THE GPU: {warm['why']}")
                bad += 1
                continue
            np = warm["np"]
            got = {"ours": [], "llama": []}
            for i in range(a.reps):
                self.quiet()
                for who in (("ours", "llama") if i % 2 == 0 else ("llama", "ours")):
                    r = self.ours(model, a.n, True, prompt, first) if who == "ours" else self.llama(model, np, a.n)
                    if "tg" not in r or "pp" not in r or (who == "ours" and not r["on"]):
                        self.put(f"- round {i + 1}, {who}: no number: {r.get('why', '')}")
                        bad += 1
                        continue
                    got[who].append(r)
            if not got["ours"] or not got["llama"]:
                continue
            self.put(f"- llama.cpp: {got['llama'][0]['what']}\n")
            self.put(f"| {np}-token prompt | ail-llm tok/s (lowest to highest) | llama.cpp tok/s | ratio |\n|---|---|---|---|")
            for key, what in (("pp", "reading the prompt"), ("tg", "generating")):
                o, l = [x[key] for x in got["ours"]], [x[key] for x in got["llama"]]
                mo, ml = statistics.median(o), statistics.median(l)
                self.put(f"| {what} | {mo:.1f} ({min(o):.1f} to {max(o):.1f}) | {ml:.1f} ({min(l):.1f} to {max(l):.1f}) | {mo / ml:.2f} |")
        self.put(f"\nLog: {self.log}")
        print(f"done: {self.md}")
        return 1 if bad else 0


p = argparse.ArgumentParser()
p.add_argument("cmd", choices=["fetch", "race"])
p.add_argument("--models", required=True)
p.add_argument("--work", default=".")
p.add_argument("--ours")
p.add_argument("--llama-bench")
p.add_argument("--reps", type=int, default=5)
p.add_argument("-n", type=int, default=128)
p.add_argument("--device", default="", help="AIL_GPU values: tokens are checked on each, the first is timed")
p.add_argument("--only", default="", help="regular expression on the file name")
p.add_argument("--timeout", type=int, default=900)
p.add_argument("--no-wait", action="store_true", help="do not wait for a quiet machine (tests)")
p.add_argument("--keep-env", action="store_true", help="tests on a machine with no GPU: keep AIL_LLM_* and take any llama-bench")
a = p.parse_args()
if a.cmd == "fetch":
    fetch(a.models)
else:
    sys.exit(Race(a).race())
