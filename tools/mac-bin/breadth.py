#!/usr/bin/env python3
"""Mac GPU table: our program against llama.cpp's Metal llama-bench on several model families, a file at a time.
  breadth.py --ours PROGRAM[@NAME=VALUE][,PROGRAM2] --llama-bench PATH [--dir DIR] [--only REGEX] [--reps 3] [--remove]
For each file: fetch it (stops if fewer than 11 GiB would stay free), check its sha256, 32 greedy tokens GPU against CPU,
one run with stage times, then --reps rounds in turn (order turned each round) of a short and a long prompt with 128
tokens written. --fetch-only fetches the next file of --only and stops. --remove deletes each file this script fetched
(NAME.by-breadth marks them; a file that was there before is never deleted) right after its rounds (Kaleb's standing yes covers those named -claude); without
it the script stops after one file, so the disk never fills. Writes DIR/breadth-STAMP.md and .log."""
import argparse, csv, hashlib, io, json, os, re, shutil, statistics, subprocess, sys, time, urllib.request
HF = "https://huggingface.co/"
# label, file, repo, the form asked of our program
MODELS = [
    ("Pythia 1.4B", "pythia-1.4b.Q4_K_M.gguf", "mradermacher/pythia-1.4b-GGUF"),
    ("Granite 4.0 H 1B (Mamba-2, attention)", "granite-4.0-h-1b-Q4_K_M.gguf", "ibm-granite/granite-4.0-h-1b-GGUF"),
    ("LFM2 1.2B (convolutions, attention)", "LFM2-1.2B-Q4_K_M.gguf", "LiquidAI/LFM2-1.2B-GGUF"),
    ("Falcon-H1 0.5B (Mamba-2 beside attention)", "Falcon-H1-0.5B-Instruct-Q4_K_M.gguf", "tiiuae/Falcon-H1-0.5B-Instruct-GGUF"),
    ("RWKV 7 1.5B", "rwkv7-1.5B-world.Q4_K_M.gguf", "mradermacher/rwkv7-1.5B-world-GGUF"),
    ("Mamba 1.4B", "mamba-1.4b-hf.Q4_K_M.gguf", "mradermacher/mamba-1.4b-hf-GGUF"),
    ("Qwen 3.5 0.8B (delta nets, attention)", "Qwen3.5-0.8B-Q4_K_M.gguf", "unsloth/Qwen3.5-0.8B-GGUF"),
    ("LFM3 1.7B", "LFM3-1.7B-Q4_K_M.gguf", "LiquidAI/LFM3-1.7B-GGUF"),
    ("Gemma 4 E2B", "gemma-4-E2B-it-Q4_K_M.gguf", "unsloth/gemma-4-E2B-it-GGUF"),
    ("Llama 3.2 1B", "Llama-3.2-1B-Instruct-Q4_K_M.gguf", "bartowski/Llama-3.2-1B-Instruct-GGUF"),
    ("Qwen3 1.7B", "Qwen3-1.7B-Q4_K_M.gguf", "unsloth/Qwen3-1.7B-GGUF"),
    ("Gemma 3 1B", "gemma-3-1b-it-Q4_K_M.gguf", "unsloth/gemma-3-1b-it-GGUF"),
    ("OLMo 2 1B", "OLMo-2-0425-1B-Instruct-Q4_K_M.gguf", "allenai/OLMo-2-0425-1B-Instruct-GGUF"),
]
S = ("The lighthouse keeper wrote down the weather, the ships and the tide every evening. At night the wind turned north and "
     "a small boat came in with its lamp broken, so he walked down to the harbour and helped the two fishermen ashore. ")
PROMPTS = {"short": (S + S)[:330], "long": "".join(f"Day {i}. {S}" for i in range(1, 17))}
p = argparse.ArgumentParser()
for a, k in (("--ours", dict(required=True)), ("--llama-bench", dict(required=True)), ("--dir", dict(default=os.path.expanduser("~/ail-train-work/mac-breadth"))), ("--only", dict(default="")),
             ("--fetch-only", dict(action="store_true")), ("--reps", dict(type=int, default=3)), ("-n", dict(type=int, default=128)), ("--remove", dict(action="store_true"))):
    p.add_argument(a, **k)
a = p.parse_args()
os.makedirs(a.dir, exist_ok=True)
base = os.path.join(a.dir, "breadth-" + time.strftime("%Y%m%d-%H%M"))

def put(s):
    print(s, flush=True)
    with open(base + ".md", "a") as f: f.write(s + "\n")

def run(cmd, env=None):
    e = dict(os.environ, AIL_LLM_IGNORE_EOS="1", **(env or {}))
    try: r = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=e, timeout=900)
    except (subprocess.TimeoutExpired, OSError) as err:
        with open(base + ".log", "a") as f: f.write(f"$ {' '.join(c[:80] for c in cmd)} {env or ''}\nNO RUN: {type(err).__name__} {str(err)[:300]}\n")
        return "", ""
    o, x = r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace")
    with open(base + ".log", "a") as f: f.write(f"$ {' '.join(c[:80] for c in cmd)} {env or ''}\nrc={r.returncode}\n{o[:4000]}\n{x[:20000]}\n")
    return o, x

MX = {"AIL_GPU_GEMM_MX": "64 64 32 hmma nopf"}
def ours(exe, model, text, n, form, env=None):
    # Up to PR 838 a plain run sets this for GGUF files and a named form does not; later builds pick their tiles themselves.
    if "838" in os.path.basename(exe) and form != "off": env = {**MX, **(env or {})}
    # PROGRAM@NAME=VALUE is the program with that setting.
    exe, *kv = exe.split("@")
    env = {**dict(v.split("=", 1) for v in kv), **(env or {})}
    # PROGRAM@FORM=cpu: the fastest settings of the processor, which a kind must beat to run on the GPU by itself.
    cpu = env.pop("FORM", "") == "cpu"
    _, x = run([exe, model, text, "-n", str(n), "--temp", "0", "--no-lookup", "--gpu-token", "off" if cpu else form, *(["--act", "exact"] if form == "off" else [])], env)
    ids = re.search(r"^ids ([0-9 ]+)", x, re.M)
    m = re.search(r"prompt (\d+) tok in \d+ ms \(([0-9.]+) tok/s\).*generated (\d+) tok in \d+ ms \(([0-9.]+) tok/s\)(.*)", x)
    if not m: return None
    return dict(ids=ids.group(1).split() if ids else [], np=int(m[1]), pp=float(m[2]), tg=float(m[4]), gpu="token" in m[5] and form != "off" and not cpu, err=x)

def bench(model, np, n):
    r = {}
    for k, w in (("pp", ["-p", str(np), "-n", "0"]), ("tg", ["-p", "0", "-n", str(n), "-d", str(np)])):
        o, x = run([a.llama_bench, "-m", model, "-ngl", "99", "-fa", "1", "-r", "1", "-o", "csv"] + w)
        rows = list(csv.DictReader(io.StringIO(o)))
        if not rows: return None
        r[k] = float(rows[-1]["avg_ts"])
        r["what"] = f"{rows[-1].get('build_commit')} b{rows[-1].get('build_number')} {rows[-1].get('backends')}"
    return r

# A file this script fetches ends in -claude: Kaleb's word of 2027-01-01 2:30 PM ET is that those are ours to delete.
def here(name):
    path = os.path.join(a.dir, name)
    return path if os.path.exists(path) else path[:-5] + "-claude.gguf"

def fetch(name, repo):
    path = here(name)
    if os.path.exists(path): return path, os.path.exists(path + ".by-breadth")
    with urllib.request.urlopen(f"{HF}api/models/{repo}/tree/main") as r: meta = next(x for x in json.load(r) if x["path"] == name)
    if shutil.disk_usage(a.dir).free - meta["size"] < 11 * 2**30:
        put(f"SKIPPED {name}: {meta['size']/2**30:.2f} GiB would leave fewer than 11 GiB free"); return None, False
    h = hashlib.sha256()
    with urllib.request.urlopen(f"{HF}{repo}/resolve/main/{name}") as r, open(path + ".part", "wb") as f:
        while b := r.read(1 << 22): h.update(b); f.write(b)
    if h.hexdigest() != meta["lfs"]["oid"]: sys.exit(f"STOP: {path}.part has another sha256 than {repo} names")
    os.replace(path + ".part", path)
    open(path + ".by-breadth", "w").close()
    return path, True

if a.fetch_only:
    # The first file of --only that is not there, outside the quiet booking; a later run with the same --only times it.
    for label, name, repo in MODELS:
        if (not a.only or re.search(a.only, name, re.I)) and not os.path.exists(here(name)):
            print("fetched", fetch(name, repo)[0]); break
    sys.exit()
exes = a.ours.split(",")
put(f"# Mac GPU, {time.strftime('%Y-%m-%d %H:%M')}: medians of {a.reps} rounds, {a.n} tokens written, tok/s\n\nours: {', '.join(exes)}\n")
if any("838" in os.path.basename(e) for e in exes): put(f"PR 838's program runs with AIL_GPU_GEMM_MX=\"{MX['AIL_GPU_GEMM_MX']}\", which a run without flags sets by itself.\n")
put("| file | prompt | program | prompt tok/s | llama.cpp | share | writing tok/s | llama.cpp | share | ran on |\n|---|---:|---|---:|---:|---:|---:|---:|---:|---|")
for label, name, repo in MODELS:
    if a.only and not re.search(a.only, name, re.I): continue
    path, mine = fetch(name, repo)
    if not path: continue
    notes = []
    for e in exes:
        c, g = ours(exes[0], path, PROMPTS["short"], 32, "off"), ours(e, path, PROMPTS["short"], 32, "stdh")
        nc, ng = len(c["ids"]) if c else 0, len(g["ids"]) if g else 0
        if nc != 32 or ng != 32: notes.append(f"{os.path.basename(e)}: NOT CHECKED, {nc} ids on the CPU and {ng} on the GPU")
        else:
            k = next((i for i in range(32) if c["ids"][i] != g["ids"][i]), None)
            notes.append(f"{os.path.basename(e)}: " + ("32 greedy tokens as on the CPU" if k is None else f"tokens part from the CPU's after {k}"))
        ours(e, path, PROMPTS["long"], 16, "stdh", dict(AIL_GPU_PREFILL_TIMING="1", AIL_GPU_TOKEN_TIMING="1", AIL_LLM_TIME_PROMPT="1", AIL_LLM_HYB_PROF="1"))
    for pn, text in PROMPTS.items():
        got = {e: [] for e in exes}; ll = []; np = ours(exes[0], path, text, 2, "stdh")
        if not np: put(f"| {label} | {pn} | no run, see the log |"); continue
        # llama-bench warms up by itself: a run of each of ours that does not count.
        for e in exes: ours(e, path, text, 16, "stdh")
        for i in range(a.reps):
            for w in (exes + ["llama"])[:: 1 if i % 2 == 0 else -1]:
                r = bench(path, np["np"], a.n) if w == "llama" else ours(w, path, text, a.n, "stdh")
                if r: (ll if w == "llama" else got[w]).append(r)
        for e in exes:
            if not got[e] or not ll: put(f"| {label} | {np['np']} | {os.path.basename(e)} | no run, see the log |"); continue
            md = lambda rs, k: statistics.median(r[k] for r in rs)
            o, t, lo, lt = md(got[e], "pp"), md(got[e], "tg"), md(ll, "pp"), md(ll, "tg")
            put(f"| {label} | {np['np']} | {os.path.basename(e)} | {o:.0f} | {lo:.0f} | {100*o/lo:.0f}% | {t:.1f} | {lt:.1f} | {100*t/lt:.0f}% | {'GPU' if got[e][0]['gpu'] else 'CPU'} |")
    with open(base + ".notes", "a") as f: f.write(f"{label}: {'; '.join(notes)}; llama.cpp {ll[0]['what'] if ll else '?'}\n")
    if mine and a.remove: os.remove(path); os.remove(path + ".by-breadth")
    elif mine: print(f"kept {path}; run again with --remove once Kaleb has said yes"); break
put("\n" + (open(base + ".notes").read() if os.path.exists(base + ".notes") else ""))
