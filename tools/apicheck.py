#!/usr/bin/env python3
"""Compares `serve --http` with llama.cpp's server, request by request.

    tools/apicheck.py BIN LLAMA_SERVER MODEL.gguf

Starts both servers on the same file and sends each the same requests to the
routes that need no pass of the model: `/health`, `/v1/models`, `/tokenize`,
`/detokenize` and `/apply-template`. The answers have to be equal, and a
request one refuses the other has to refuse. Then both answer the same greedy
completions and chats with `logprobs`, `logit_bias` and the penalties: the
same tokens, each probability within NEAR (the two round their products
differently), and a streamed answer has to be the whole one. Last, six
requests at once have to get the answers they got alone. Takes about a minute
with a 0.5B model. Exits 1 on a difference.
"""
import http.client
import json
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import os
# The exact mode where a run names none (src/llm/auto.ail).
os.environ.setdefault("AIL_LLM_AUTO", "0")

TEXTS = ["Hello é <|im_end|>", "", " ", "  two  spaces\n\n", "🎉🫠 a\u200db", "<s>[INST]x</s>", "naïve 1234 fn main()\n    print(1)",
         "<|im_start|>user\nhi<|im_end|>", "日本語 и русский", "a" * 300]
CHATS = [
    {"messages": [{"role": "user", "content": "hi"}]},
    {"messages": [{"role": "system", "content": "Be short."}, {"role": "user", "content": "hi"},
                  {"role": "assistant", "content": "Hello."}, {"role": "user", "content": "Weather?"}],
     "tools": [{"type": "function", "function": {"name": "get_weather", "description": "The weather.",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]},
]


def unnamed(answer):
    """An answer's choices without its calls' ids, which are new each time."""
    choices = json.loads(json.dumps(answer.get("choices")))
    for c in choices or []:
        for t in (c.get("message") or {}).get("tool_calls") or []:
            t.pop("id", None)
    return choices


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


# Largest difference of two logarithms of a probability, for the output's own
# tokens and the likeliest one beside it.
NEAR = 0.35


def generations():
    """Greedy requests: (path, body)."""
    count = {"prompt": "Count: 1, 2, 3,", "max_tokens": 12, "temperature": 0}
    sea = {"prompt": "The sea is", "max_tokens": 24, "temperature": 0}
    hi = {"messages": [{"role": "user", "content": "Name three colors."}], "max_tokens": 16, "temperature": 0}
    yield "/v1/completions", dict(count, logprobs=3)
    yield "/v1/completions", dict(count, logprobs=1, stop=["7"])
    yield "/v1/completions", dict(sea, logprobs=1, presence_penalty=1.0)
    yield "/v1/completions", dict(sea, logprobs=1, frequency_penalty=0.8)
    yield "/v1/completions", dict(sea, logprobs=1, frequency_penalty=0.5, presence_penalty=0.5, repeat_last_n=8)
    yield "/v1/completions", dict(count, logprobs=1, logit_bias={"19": -100})
    yield "/v1/completions", dict(count, logprobs=1, logit_bias=[[" and", 30], [19, False]])
    yield "/v1/chat/completions", dict(hi, logprobs=True, top_logprobs=2)
    yield "/v1/chat/completions", dict(hi, logprobs=True, top_logprobs=1, logit_bias={" blue": False, " Blue": False})


def answer(j):
    c = j["choices"][0]
    text = c["text"] if "text" in c else c["message"].get("content") or ""
    return text, c["finish_reason"], (c.get("logprobs") or {}).get("content")


def streamed(port, path, body):
    """The same three of the answer sent as events."""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    text, why, probs = "", None, []
    try:
        c.request("POST", path, json.dumps(dict(body, stream=True)))
        for line in c.getresponse():
            if line.startswith(b"data: {"):
                x = json.loads(line[6:])["choices"][0]
                text += x["text"] if "text" in x else x["delta"].get("content") or ""
                why = x["finish_reason"] or why
                probs += (x.get("logprobs") or {}).get("content") or []
    finally:
        c.close()
    return text, why, probs


PERSON = {"type": "object", "properties": {
    "name": {"type": "string", "maxLength": 20}, "age": {"type": "integer", "minimum": 18, "maximum": 99},
    "email": {"type": "string", "pattern": "^[a-z]+@[a-z]+\\.com$"}, "born": {"type": "string", "format": "date"},
    "pets": {"type": "array", "items": {"enum": ["cat", "dog", "fish"]}, "minItems": 1, "maxItems": 3},
    "address": {"$ref": "#/$defs/address"}}, "required": ["name", "age", "email", "pets"],
    "$defs": {"address": {"type": "object", "properties": {"city": {"type": "string"}, "zip": {"type": ["string", "null"]}},
                          "required": ["city"], "additionalProperties": False}}}
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "The weather in a city", "parameters": {
             "type": "object", "properties": {"city": {"type": "string"}, "unit": {"enum": ["C", "F"]}}, "required": ["city"]}}},
         {"type": "function", "function": {"name": "send_mail", "description": "Sends a mail", "parameters": {
             "type": "object", "properties": {"to": {"type": "string"}, "text": {"type": "string"}}, "required": ["to", "text"]}}}]


def shapes():
    """Greedy requests whose answer must have a form, and what it must be."""
    def ask(text, **more):
        return "/v1/chat/completions", dict(messages=[{"role": "user", "content": text}], temperature=0, max_tokens=200, **more)
    raw = dict(prompt="A person as JSON: ", max_tokens=200, temperature=0)
    yield "/v1/completions", dict(raw, json_schema=PERSON)
    yield "/v1/completions", dict(raw, json_schema={})
    yield "/v1/completions", dict(raw, json_schema={"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 5})
    yield "/v1/completions", dict(raw, json_schema={"anyOf": [{"const": "none"}, {"type": "object", "additionalProperties": {"type": "integer"}}]})
    yield "/v1/completions", dict(prompt="Is water wet? ", max_tokens=20, temperature=0, grammar='root ::= ("yes" | "no") ", " [a-z ]{5,30} "."')
    yield ask("Invent a person who likes animals.", response_format={"type": "json_schema", "json_schema": {"name": "person", "schema": PERSON}})
    yield ask("Name three colors with their hex codes, as JSON.", response_format={"type": "json_object"})
    yield ask("Hello there!", tools=TOOLS, tool_choice="required")
    yield ask("What is the weather in Rome?", tools=TOOLS, tool_choice="required", parallel_tool_calls=False)
    yield ask("What is the weather in Rome?", tools=TOOLS, tool_choice={"type": "function", "function": {"name": "send_mail"}})


def shaped(a):
    """What an answer to `shapes` says: JSON as its value, calls with their arguments, and why it ended."""
    if a[0] != 200:
        return a
    c = a[1]["choices"][0]
    calls = [(t["function"]["name"], json.loads(t["function"]["arguments"])) for t in c.get("message", {}).get("tool_calls") or []]
    text = c["text"] if "text" in c else c["message"]["content"] or ""
    try:
        text = json.loads(text)
    except ValueError:
        pass
    return text, calls, c["finish_reason"]


def same_shape(x, y, body):
    """Whether two answers to a request of `shapes` say the same, or part at a token that both find about as likely."""
    a, b = shaped(x), shaped(y)
    if a == b:
        return True
    if x[0] != 200 or y[0] != 200:
        return False
    if body.get("tool_choice") and a[1] and not b[1]:
        return True  # llama.cpp lets a model that must call a tool talk on instead.
    if "response_format" in body and y[1]["choices"][0]["logprobs"]["content"][0]["token"].startswith("```"):
        return isinstance(a[0], dict)  # llama.cpp also lets the model put the JSON in a code fence.
    p, q = (v[1]["choices"][0]["logprobs"]["content"] for v in (x, y))
    for s, t in zip(p, q):
        if s["id"] != t["id"]:
            return all(any(o["id"] == b["id"] and abs(o["logprob"] - a["logprob"]) < 2 * NEAR for o in a["top_logprobs"])
                       for a, b in ((s, t), (t, s)))
    return False


def close(x, y):
    """Whether the tokens and probabilities `x` and `y` are the same."""
    if [t["id"] for t in x] != [t["id"] for t in y] or [t["bytes"] for t in x] != [t["bytes"] for t in y]:
        return False
    return all(abs(a["logprob"] - b["logprob"]) < NEAR and len(a["top_logprobs"]) == len(b["top_logprobs"])
               and abs(a["top_logprobs"][0]["logprob"] - b["top_logprobs"][0]["logprob"]) < NEAR for a, b in zip(x, y))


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
        for path, body in generations():
            n += 2
            x, y = (answer(call(p, "POST", path, body)[1]) for p in (at, at + 1))
            if x[:2] != y[:2] or not close(x[2], y[2]):
                bad += 1
                show = lambda v: (v[0], v[1], [(t["token"], round(t["logprob"], 3)) for t in v[2] or []])
                print(f"POST {path} {json.dumps(body)}\n  ours   {show(x)}\n  theirs {show(y)}")
            if streamed(at, path, body) != x:
                bad += 1
                print(f"POST {path} {json.dumps(body)}: the stream is not the whole answer")
        for path, body in shapes():
            n += 1
            many = dict(body, logprobs=10) if "prompt" in body else dict(body, logprobs=True, top_logprobs=10)
            x, y = (call(p, "POST", path, many) for p in (at, at + 1))
            if not same_shape(x, y, body):
                bad += 1
                print(f"POST {path} {json.dumps(body)[:300]}\n  ours   {shaped(x)}\n  theirs {shaped(y)}")
        # The same requests, six at once: the answers they have alone.
        asked = list(generations()) + list(shapes())
        alone = [call(at, "POST", path, body) for path, body in asked]
        with ThreadPoolExecutor(6) as pool:
            together = list(pool.map(lambda q: call(at, "POST", *q), asked))
        for (path, body), x, y in zip(asked, alone, together):
            n += 1
            if x[0] != 200 or unnamed(x[1]) != unnamed(y[1]):
                bad += 1
                print(f"POST {path} {json.dumps(body)[:300]}: not the same with others at once\n  alone    {str(x)[:400]}\n  together {str(y)[:400]}")
    finally:
        a.kill()
        b.kill()
    print(f"apicheck: {n - bad} of {n} answers as they should be")
    sys.exit(bad > 0)


main()
