#!/usr/bin/env python3
"""Checks `serve` against one-shot runs, from several clients at once.

    tools/servecheck.py BIN MODEL [SERVE FLAGS...]

Three clients send prompts that share beginnings of 1 token and more, some
leave before their answer, and every greedy answer has to equal the one-shot
run of the same prompt. Then three prompts with one long beginning come at
once to a busy server, which has to read it once. Then 60 completions and 60 chats may not add memory
mappings (`fs.map` never releases one, and Linux allows 65,530): Linux only.
Then token ids the model doesn't have, and a prompt far past its context, have
to be refused at once.
Takes about a minute with a 0.5B model. Exits 1 at the first kind of failure.
"""
import http.client
import json
import os
import random
import re
import subprocess
import sys
import threading
import time

# The exact mode where a run names none (src/llm/auto.ail).
os.environ.setdefault("AIL_LLM_AUTO", "0")

BIN, MODEL, FLAGS = sys.argv[1], sys.argv[2], sys.argv[3:]
WORDS = "river mill boats rain old wait singer mix vocal warm snare bass verse hook lead air".split()


def prompts():
    r = random.Random(1)
    base = " ".join(r.choice(WORDS) for _ in range(60))
    out = [base + ". " + " ".join(r.choice(WORDS) for _ in range(n)) + ":" for n in (3, 9, 20)]
    first, second = base.split()[:2]
    # One and two first words in common with the long ones.
    out += [f"{first} is a word that", f"{first} {second} are two words that", "Count: 1, 2, 3, 4,"]
    return [(p, n) for p, n in zip(out, (17, 1, 24, 17, 8, 24))]


class Server:
    def __init__(self):
        self.p = subprocess.Popen([BIN, "serve", MODEL, "--http", "127.0.0.1:0", *FLAGS],
                                  stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True)
        for line in self.p.stderr:
            m = re.search(r"listening on http://127\.0\.0\.1:(\d+)", line)
            if m:
                self.port = int(m.group(1))
                break
        else:
            sys.exit("servecheck: the server did not start")
        threading.Thread(target=self.p.stderr.read, daemon=True).start()

    def post(self, body, wait=True):
        """(status, answer), or None without waiting for one."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=300)
        try:
            c.request("POST", "/v1/completions", json.dumps(body))
            if not wait:
                time.sleep(0.1)
                return None
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()

    def stream(self, body, leave=False):
        """(status, answer) of the same request with "stream": true, the text
        joined from its events; None when the client leaves after two."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=300)
        try:
            c.request("POST", "/v1/completions", json.dumps(dict(body, stream=True)))
            r = c.getresponse()
            text, last, n = "", None, 0
            for line in r:
                if line.startswith(b"data: {"):
                    last = json.loads(line[6:])
                    text += last["choices"][0]["text"]
                    n += 1
                    if leave and n == 2:
                        return None
                elif line.startswith(b"data: [DONE]"):
                    last["choices"][0]["text"] = text
                    return r.status, last
            return r.status, f"the stream ended after {n} events with no [DONE]"
        finally:
            c.close()

    def mappings(self):
        with open(f"/proc/{self.p.pid}/maps") as f:
            return sum(1 for _ in f)


def one_shot(p, n):
    r = subprocess.run([BIN, MODEL, p, "-n", str(n), *FLAGS], capture_output=True, check=True)
    return r.stdout.decode("utf8", "replace").strip("\n")


def check_answers(s, cases, want):
    bad = []

    def client(k):
        r = random.Random(k)
        for _ in range(12):
            i = r.randrange(len(cases))
            p, n = cases[i]
            leave = r.random() < 0.2
            body = {"prompt": p, "max_tokens": n}
            try:
                if r.random() < 0.5:
                    got = s.stream(body, leave)
                else:
                    got = s.post(body, wait=not leave)
            except (OSError, http.client.HTTPException) as e:
                bad.append(f"no answer to {p[-40:]!r}: {e!r}")
                return
            if not leave and (got is None or got[0] != 200 or isinstance(got[1], str) or got[1]["choices"][0]["text"].strip("\n") != want[i]):
                bad.append(f"{p[-40:]!r}: {got}, one-shot {want[i]!r}")

    ts = [threading.Thread(target=client, args=(k,)) for k in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return bad


def check_shared(s):
    """Three prompts with one long new beginning come while another request
    decodes: the beginning is read once, and the answers stay the one-shot's."""
    r = random.Random(2)
    base = " ".join(r.choice(WORDS) for _ in range(200))
    ps = [f"{base} {w}:" for w in ("rain", "mill", "boats")]
    want = [one_shot(p, 12) for p in ps]
    got = [None] * 3

    def ask(k):
        got[k] = s.post({"prompt": ps[k], "max_tokens": 12})[1]

    busy = threading.Thread(target=s.post, args=({"prompt": "Count: 1, 2, 3,", "max_tokens": 150},))
    busy.start()
    time.sleep(0.3)
    ts = [threading.Thread(target=ask, args=(k,)) for k in range(3)]
    for t in ts:
        t.start()
    for t in ts + [busy]:
        t.join()
    bad = [f"shared beginning: {g}, one-shot {w!r}" for g, w in zip(got, want)
           if g is None or g["choices"][0]["text"].strip("\n") != w]
    again = sum(g["usage"]["reused_tokens"] < 100 for g in got if g)
    if again > 1:
        bad.append(f"shared beginning: read {again} times")
    return bad


def check_mappings(s):
    if not os.path.exists("/proc/self/maps"):
        return []
    bad = []
    chat = {"messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 2}
    for name, body in (("completions", {"prompt": "Count: 1, 2,", "max_tokens": 2}), ("chats", chat)):
        first = s.post(body)
        if first[0] != 200:
            print(f"{name}: skipped, {first[1]}")
            continue
        at = s.mappings()
        for _ in range(60):
            s.post(body)
        grown = s.mappings() - at
        if grown > 30:
            bad.append(f"60 {name} added {grown} memory mappings")
    return bad


def check_refusals(s):
    bad = []
    for name, ids, want in (("a token past the vocabulary", [1, 99999999], 400), ("a negative token", [1, -1], 400),
                            ("a million tokens", [1] * 1000000, 400),
                            ("a body past --max-body", [1] * 2000000, 413)):
        t = time.time()
        try:
            got = s.post({"ids": ids, "max_tokens": 2})
        except (OSError, http.client.HTTPException) as e:
            return bad + [f"{name}: the server gave no answer, {e!r}"]
        if got[0] != want or time.time() - t > 20:
            bad.append(f"{name}: status {got[0]} after {time.time() - t:.1f} s")
    return bad


def main():
    cases = prompts()
    want = [one_shot(p, n) for p, n in cases]
    s = Server()
    try:
        bad = check_answers(s, cases, want)
        bad = bad or check_shared(s) or check_mappings(s) or check_refusals(s)
        if s.p.poll() is not None:
            bad.append(f"the server stopped, code {s.p.returncode}")
    finally:
        s.p.kill()
    for b in bad:
        print("FAIL", b)
    print("servecheck:", "failed" if bad else "all answers equal the one-shot runs, no mappings left behind, bad requests refused")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
