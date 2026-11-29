#!/usr/bin/env python3
"""Work ahead in `ail-llm serve` (src/llm/ahead.ail): paced sessions, off against on.

Each session runs in a new `serve` process, once with `--ahead 0` and once
with the default, and prints the client's time to the first token and to the
end of the last request:
  more    complete N tokens, pause, ask again for 2N (the same prompt)
  accept  complete N tokens, pause, send prompt + completion for N more
  typed   complete N tokens, pause, send prompt + half the completion's text
  wait    complete N tokens, pause briefly, send an unrelated prompt (the
          request arrives during work ahead: it waits at most one pass)
Every answer must have the ids the server gives with the work ahead off.

usage: tools/ahead.py BIN MODEL_DIR [-n N] [--pause S]
"""
import json
import queue
import subprocess
import sys
import threading
import time

PROMPT = "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n"
OTHER = "fn main() {\n    let xs = vec![3, 1, 2];\n"


def session(binary, model, ahead, steps, pause):
    srv = subprocess.Popen([binary, "serve", model, "--ahead", str(ahead)],
                           stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    lines = queue.Queue()
    threading.Thread(target=lambda: [lines.put(l) for l in srv.stdout], daemon=True).start()
    out = []
    first = None
    for k, step in enumerate(steps):
        if k > 0:
            time.sleep(pause if step.get("pause") is None else step["pause"])
        req = step["req"](first) if callable(step["req"]) else step["req"]
        req["id"] = k
        t0 = time.monotonic()
        srv.stdin.write(json.dumps(req) + "\n")
        srv.stdin.flush()
        t_first = None
        while True:
            try:
                line = json.loads(lines.get(timeout=300))
            except queue.Empty:
                srv.kill()
                sys.exit("request {}: no answer in 300 s".format(k))
            if "error" in line:
                sys.exit("request {}: {}".format(k, line["error"]))
            if t_first is None:
                t_first = int((time.monotonic() - t0) * 1000)
            if line.get("done"):
                break
        line["client_first"] = t_first
        line["client_total"] = int((time.monotonic() - t0) * 1000)
        out.append(line)
        if k == 0:
            first = line
    srv.stdin.close()
    srv.wait()
    return out


def main():
    args = sys.argv[1:]
    n, pause = 16, 2.0
    pos = []
    i = 0
    while i < len(args):
        if args[i] == "-n":
            n = int(args[i + 1]); i += 2
        elif args[i] == "--pause":
            pause = float(args[i + 1]); i += 2
        else:
            pos.append(args[i]); i += 1
    if len(pos) != 2:
        sys.exit(__doc__)
    binary, model = pos
    start = {"req": {"prompt": PROMPT, "max_tokens": n}}
    sessions = {
        "more": [start, {"req": {"prompt": PROMPT, "max_tokens": 2 * n}}],
        "accept": [start, {"req": lambda f: {"prompt": PROMPT + f["text"], "max_tokens": n}}],
        "typed": [start, {"req": lambda f: {"prompt": PROMPT + f["text"][:len(f["text"]) // 2],
                                            "max_tokens": n}}],
        "wait": [start, {"req": {"prompt": OTHER, "max_tokens": n}, "pause": 0.3}],
    }
    print("{:<7} {:>4} {:>9} {:>9} {:>9} {:>9}  {}".format(
        "session", "mode", "first_ms", "total_ms", "reused", "memo_ms", "same"))
    fails = 0
    for name, steps in sessions.items():
        ref = None
        for ahead in (0, 64):
            got = session(binary, model, ahead, steps, pause)
            last = got[-1]
            if ref is None:
                ref = [g["ids"] for g in got]
            same = [g["ids"] for g in got] == ref
            fails += 0 if same else 1
            print("{:<7} {:>4} {:>9} {:>9} {:>9} {:>9}  {}".format(
                name, "on" if ahead else "off", last["client_first"], last["client_total"],
                "{}/{}".format(last["reused_tokens"], last["prompt_tokens"]), last["ms_first"],
                "yes" if same else "NO"), flush=True)
    print("all match" if fails == 0 else "{} differ".format(fails))
    sys.exit(1 if fails else 0)


main()
