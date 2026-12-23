#!/usr/bin/env python3
"""The lyric assistant's GPU cache growing past its first 4,096 positions, in one open `serve`.
  q35_grow_job.py AIL_LLM_BINARY MODEL_DIR [cpu]
Three asks that share a long start: one that fits, one whose answer passes the first size, one more. The same with the
size fixed from the start (--gpu-ctx 8192): the tokens have to be the same. With `cpu`, also the second ask with the size
fixed at 4,096, which is what happened before: all of it on the CPU (minutes, and about 3 GB more memory).
Writes nothing to disk. The model is only read. Exits 1 when the tokens differ or an ask left the GPU."""
import json, os, subprocess, sys, tempfile, time

exe, model = sys.argv[1:3]
here = os.path.dirname(os.path.abspath(__file__))
text = open(os.path.join(here, "prompt.txt")).read()
N = int(os.environ.get("EXAMPLES", "23")); OUT = int(os.environ.get("OUT", "400")); BIG = os.environ.get("BIG", "8192"); SMALL = os.environ.get("SMALL", "4096")
SYS = "You are a lyric-writing assistant. Answer with the lines only.\n" + "\n\n".join(f"Example {i}.\n{text}" for i in range(1, N + 1))
ASKS = [("Give me one line about a night train.", 16), ("Write a song of sixty lines about an empty kitchen.", OUT), ("Write a song of sixty lines about the first snow.", OUT)]

def session(name, flags, asks):
    print(f"== {name}", flush=True)
    err = tempfile.TemporaryFile("w+")
    t = time.time()
    p = subprocess.Popen([exe, "serve", model, "--gpu-token", "q35", "--hello", *flags], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True)
    p.stdout.readline()
    print(f"  ready after {1000 * (time.time() - t):.0f} ms")
    out = []
    for user, n in asks:
        t = time.time()
        p.stdin.write(json.dumps({"id": 1, "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": user}], "think": False, "max_tokens": n}) + "\n"); p.stdin.flush()
        while True:
            l = p.stdout.readline()
            if not l: sys.exit("serve ended")
            j = json.loads(l)
            if "error" in j: sys.exit(j["error"])
            if j.get("done"): break
        wall = 1000 * (time.time() - t); k = len(j["ids"]); out.append(j["ids"])
        rss = int(subprocess.run(["ps", "-o", "rss=", "-p", str(p.pid)], capture_output=True, text=True).stdout or 0) >> 10
        rate = (k - 1) / max(wall - j["ms_first"], 1) * 1000
        print(f"  {j['prompt_tokens']} tokens, {j['reused_tokens']} not read again, room asked for {n}: first word after {j['ms_first']} ms, {k} tokens at {rate:.1f} a second, ends at position {j['prompt_tokens'] + k}, memory {rss} MB", flush=True)
    p.stdin.close(); p.wait(); err.seek(0)
    lines = [l.strip() for l in err if "cache" in l]
    for l in lines: print("  said:", l)
    return out, any("on the CPU" in l and "not its bits" not in l for l in lines)

grown, off = session("grows when needed", [], ASKS)
fixed, _ = session(f"fixed at {BIG} from the start", ["--gpu-ctx", BIG], ASKS)
same = grown == fixed
print(f"== tokens {'the same' if same else 'DIFFER'}; {'an ask LEFT the GPU' if off else 'every ask ran on the GPU'}")
if "cpu" in sys.argv[3:]:
    cpu, _ = session(f"as before, fixed at {SMALL}: on the CPU", ["--gpu-ctx", SMALL], ASKS[1:2])
sys.exit(0 if same and not off else 1)
