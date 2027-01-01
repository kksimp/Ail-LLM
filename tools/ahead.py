#!/usr/bin/env python3
"""Work ahead in `ail-llm serve --http` (src/llm/ahead.ail): paced sessions, off against on.

Each session runs in a new `serve --http` process, once with `--ahead 0` and once
with `--ahead 64`, and prints the client's time to the answer of the last request
(HTTP answers come whole, so the first token arrives with the last; `ms_first`
is the server's time to the first token's logits):
  more    complete N tokens, pause, ask again for 2N (the same prompt)
  accept  complete N tokens, pause, send prompt + completion for N more
  typed   complete N tokens, pause, send prompt + half the completion's text
  wait    complete N tokens, pause briefly, send an unrelated prompt (the
          request arrives during work ahead: it waits at most one pass)
Every answer must have the ids the server gives with the work ahead off.

usage: tools/ahead.py BIN MODEL_DIR [-n N] [--pause S] [--ids "IDS"]
  --ids: the prompt as token ids (the session prompts then send ids, and
         accept/typed append the first answer's ids), for a model with no
         tokenizer worth typing to (samebits' built-in model).
"""
import http.client
import json
import socket
import subprocess
import sys
import time

import os
# The exact mode where a run names none (src/llm/auto.ail).
os.environ.setdefault("AIL_LLM_AUTO", "0")

PROMPT = "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n"
OTHER = "fn main() {\n    let xs = vec![3, 1, 2];\n"


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def post(port, req, timeout):
    """Sends one completion request; returns the parsed answer and the client's ms."""
    t0 = time.monotonic()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("POST", "/v1/completions", json.dumps(req),
              {"content-type": "application/json", "connection": "close"})
    r = c.getresponse()
    body = r.read()
    c.close()
    ms = int((time.monotonic() - t0) * 1000)
    if r.status != 200:
        raise RuntimeError("HTTP {}: {}".format(r.status, body[:200]))
    return json.loads(body), ms


def start(binary, model, ahead, extra=()):
    """Starts a server and waits until it answers; returns (process, port)."""
    port = free_port()
    srv = subprocess.Popen([binary, "serve", model, "--http", "127.0.0.1:%d" % port,
                            "--ahead", str(ahead)] + list(extra),
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    line = srv.stderr.readline()
    if "listening" not in line:
        srv.kill()
        raise RuntimeError("server did not start: " + line.strip())
    return srv, port


def session(binary, model, ahead, steps, pause, timeout=300):
    """Runs `steps` against a fresh server; each answer gets `client_ms`."""
    srv, port = start(binary, model, ahead)
    out = []
    first = None
    try:
        for k, step in enumerate(steps):
            if k > 0:
                time.sleep(pause if step.get("pause") is None else step["pause"])
            req = step["req"](first) if callable(step["req"]) else dict(step["req"])
            got, ms = post(port, req, timeout)
            ch = got["choices"][0]
            ch["client_ms"] = ms
            ch["usage"] = got["usage"]
            out.append(ch)
            if k == 0:
                first = ch
    finally:
        srv.kill()
        srv.wait()
    return out


def sessions(n, ids=None):
    if ids is None:
        start_req = {"prompt": PROMPT, "max_tokens": n}
        return {
            "more": [{"req": start_req}, {"req": {"prompt": PROMPT, "max_tokens": 2 * n}}],
            "accept": [{"req": start_req},
                       {"req": lambda f: {"prompt": PROMPT + f["text"], "max_tokens": n}}],
            "typed": [{"req": start_req},
                      {"req": lambda f: {"prompt": PROMPT + f["text"][:len(f["text"]) // 2],
                                         "max_tokens": n}}],
            "wait": [{"req": start_req}, {"req": {"prompt": OTHER, "max_tokens": n}, "pause": 0.3}],
        }
    start_req = {"prompt": ids, "max_tokens": n}
    other = ids[len(ids) // 2:]
    return {
        "more": [{"req": start_req}, {"req": {"prompt": ids, "max_tokens": 2 * n}}],
        "accept": [{"req": start_req},
                   {"req": lambda f: {"prompt": ids + f["ids"], "max_tokens": n}}],
        "typed": [{"req": start_req},
                  {"req": lambda f: {"prompt": ids + f["ids"][:len(f["ids"]) // 2], "max_tokens": n}}],
        "wait": [{"req": start_req}, {"req": {"prompt": other, "max_tokens": n}, "pause": 0.3}],
    }


def compare(binary, model, n, pause, ids=None, show=True):
    """Every session off and on; returns the number of sessions whose ids differ."""
    if show:
        print("{:<7} {:>4} {:>9} {:>9} {:>9}  {}".format(
            "session", "mode", "client_ms", "ms_first", "reused", "same"))
    fails = 0
    for name, steps in sessions(n, ids).items():
        ref = None
        for ahead in (0, 64):
            got = session(binary, model, ahead, steps, pause)
            last = got[-1]
            if ref is None:
                ref = [g["ids"] for g in got]
            same = [g["ids"] for g in got] == ref
            fails += 0 if same else 1
            if show:
                u = last["usage"]
                print("{:<7} {:>4} {:>9} {:>9} {:>9}  {}".format(
                    name, "on" if ahead else "off", last["client_ms"], u["ms_first"],
                    "{}/{}".format(u["reused_tokens"], u["prompt_tokens"]),
                    "yes" if same else "NO"), flush=True)
    return fails


def main():
    args = sys.argv[1:]
    n, pause, ids = 16, 2.0, None
    pos = []
    i = 0
    while i < len(args):
        if args[i] == "-n":
            n = int(args[i + 1]); i += 2
        elif args[i] == "--pause":
            pause = float(args[i + 1]); i += 2
        elif args[i] == "--ids":
            ids = [int(t) for t in args[i + 1].split()]; i += 2
        else:
            pos.append(args[i]); i += 1
    if len(pos) != 2:
        sys.exit(__doc__)
    fails = compare(pos[0], pos[1], n, pause, ids)
    print("all match" if fails == 0 else "{} differ".format(fails))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
