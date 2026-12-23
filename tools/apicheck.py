#!/usr/bin/env python3
"""Compares `serve --http` with llama.cpp's server, request by request.

    tools/apicheck.py BIN LLAMA_SERVER MODEL.gguf

Starts both servers on the same file and sends each the same requests to the
routes that need no pass of the model: `/health`, `/v1/models`, `/tokenize`,
`/detokenize` and `/apply-template`. The answers have to be equal, and a
request one refuses the other has to refuse. Takes seconds with a 0.5B model.
Exits 1 on a difference.
"""
import http.client
import json
import random
import subprocess
import sys
import time

TEXTS = ["Hello é <|im_end|>", "", " ", "  two  spaces\n\n", "🎉🫠 a\u200db", "<s>[INST]x</s>", "naïve 1234 fn main()\n    print(1)",
         "<|im_start|>user\nhi<|im_end|>", "日本語 и русский", "a" * 300]
CHATS = [
    {"messages": [{"role": "user", "content": "hi"}]},
    {"messages": [{"role": "system", "content": "Be short."}, {"role": "user", "content": "hi"},
                  {"role": "assistant", "content": "Hello."}, {"role": "user", "content": "Weather?"}],
     "tools": [{"type": "function", "function": {"name": "get_weather", "description": "The weather.",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]},
]


def call(port, method, path, body=None):
    """(status, JSON) of one request."""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        c.request(method, path, body if body is None or isinstance(body, str) else json.dumps(body))
        r = c.getresponse()
        return r.status, json.loads(r.read())
    finally:
        c.close()


def start(args, port):
    """The process of a server once it answers `/health` on `port`."""
    p = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(600):
        try:
            if call(port, "GET", "/health")[0] == 200:
                return p
        except OSError:
            pass
        if p.poll() is not None:
            break
        time.sleep(0.1)
    p.kill()
    sys.exit(f"apicheck: {args[0]} did not start")


def requests():
    for path in ("/health", "/v1/health"):
        yield "GET", path, None
    for t in TEXTS:
        for more in ({}, {"add_special": True}, {"parse_special": False}, {"with_pieces": True}):
            yield "POST", "/tokenize", dict(more, content=t)
    yield "POST", "/tokenize", {"content": ["a <|im_end|>", 7, "b"], "add_special": True}
    yield "POST", "/tokenize", {"content": [1, 2, 3]}
    yield "POST", "/tokenize", {}
    yield "POST", "/tokenize", "not JSON"
    r = random.Random(1)
    for n in (0, 1, 5, 40):
        yield "POST", "/detokenize", {"tokens": [r.randrange(1000) for _ in range(n)]}
    yield "POST", "/detokenize", {}
    yield "POST", "/detokenize", {"tokens": [10**8]}
    for c in CHATS:
        yield "POST", "/apply-template", c
    yield "POST", "/apply-template", {}
    yield "GET", "/no/such/route", None


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    ours, theirs, model = sys.argv[1:]
    at = random.randrange(20000, 60000)
    a = start([ours, "serve", model, "--http", f"127.0.0.1:{at}"], at)
    b = start([theirs, "-m", model, "--host", "127.0.0.1", "--port", str(at + 1), "-c", "2048", "--jinja"], at + 1)
    n = bad = 0
    try:
        for method, path, body in requests():
            n += 1
            x, y = (call(p, method, path, body) for p in (at, at + 1))
            same = x == y if y[0] == 200 else x[0] >= 400
            if not same:
                bad += 1
                print(f"{method} {path} {json.dumps(body)[:200]}\n  ours   {str(x)[:300]}\n  theirs {str(y)[:300]}")
        n += 1
        x, y = (call(p, "GET", "/v1/models")[1] for p in (at, at + 1))
        mx, my = x["data"][0], y["data"][0]
        # Ours names the file, llama.cpp its whole path, and counts no slots.
        if x["object"] != y["object"] or not my["id"].endswith(mx["id"]) or any(my["meta"].get(k) != v for k, v in mx["meta"].items()):
            bad += 1
            print(f"GET /v1/models\n  ours   {mx}\n  theirs {my}")
    finally:
        a.kill()
        b.kill()
    print(f"apicheck: {n - bad} of {n} answers equal llama.cpp's")
    sys.exit(bad > 0)


main()
