#!/usr/bin/env python3
"""The lyric assistant kept open: mix edits and lyric chats taking turns in one `serve`, against a fresh start for each.
  q35_serve_job.py AIL_LLM_BINARY MODEL_DIR
Writes nothing to disk. The model is only read."""
import json, os, subprocess, sys, time

exe, model = sys.argv[1:3]
here = os.path.dirname(os.path.abspath(__file__))
text = open(os.path.join(here, "prompt.txt")).read()
MIX = "You turn a singer's request into mix settings. Answer in one short line.\n" + "\n\n".join(f"Example {i}.\n{text}" for i in range(1, 19))
LYR = "You are a lyric-writing assistant for an adult rapper. Swearing is fine; never censor.\n" + "\n\n".join(f"Verse {i}.\n{text}" for i in range(1, 4))
SEQ = [("mix", MIX, "Make the vocal a little warmer."), ("mix", MIX, "More room on the snare, please."), ("mix", MIX, "The bass is too loud in the second verse."),
       ("lyric", LYR, "Give me four bars about a night train."), ("lyric", LYR, "Give me four bars about an empty kitchen."),
       ("mix", MIX, "Bring the ad-libs down in the hook."), ("lyric", LYR, "Give me four bars about the first snow."), ("mix", MIX, "Give the lead vocal more air.")]

def start():
    t = time.time()
    p = subprocess.Popen([exe, "serve", model, "--gpu-token", "q35", "--gpu-ctx", "6144", "--hello"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    p.stdout.readline()
    return p, 1000 * (time.time() - t)

def ask(p, sys_, user, n=48):
    t = time.time()
    p.stdin.write(json.dumps({"id": 1, "messages": [{"role": "system", "content": sys_}, {"role": "user", "content": user}], "think": False, "max_tokens": n}) + "\n"); p.stdin.flush()
    while True:
        l = p.stdout.readline()
        if not l: sys.exit("serve ended")
        j = json.loads(l)
        if "error" in j: sys.exit(j["error"])
        if j.get("done"): return j, 1000 * (time.time() - t)

def rss(p): return int(subprocess.run(["ps", "-o", "rss=", "-p", str(p.pid)], capture_output=True, text=True).stdout or 0) >> 10

p, up = start()
print(f"== one open program, ready after {up:.0f} ms")
kept = []
for kind, s, u in SEQ:
    j, wall = ask(p, s, u); kept.append(j["ids"])
    print(f"  {kind:6} {j['prompt_tokens']} tokens, {j['reused_tokens']} not read again: first word after {j['ms_first']} ms, answer of {len(j['ids'])} tokens after {wall:.0f} ms, memory {rss(p)} MB", flush=True)
p.stdin.close(); p.wait()
print("== a fresh start for each")
for i in (2, 4, 5, 6, 7):
    kind, s, u = SEQ[i]
    p, up = start(); j, wall = ask(p, s, u); p.stdin.close(); p.wait()
    k = 0
    while k < min(len(j["ids"]), len(kept[i])) and j["ids"][k] == kept[i][k]: k += 1
    print(f"  {kind:6} ask {i + 1}: ready {up:.0f} ms, first word after {j['ms_first']} ms, answer after {up + wall:.0f} ms from the start; first {k} of {len(j['ids'])} tokens the same as above", flush=True)
