#!/usr/bin/env python3
"""Sends a server bad requests and reports what it does not survive.

    tools/fuzz/server.py BIN [MODEL.gguf] [--runs N] [--seed S] [--first I] [--only PART] [--out DIR]

Starts `BIN serve MODEL --http` (without a model, on a tiny one made by gguf_file.py) and
sends it, in parts: `http` malformed requests as raw bytes; `slow` connections that stall,
close half-way or never read; `unread` long answers a client leaves unread; `json` bodies written to hurt (deep, huge, wrong types, bad
UTF-8, patterns, grammars and schemas that blow up); `random` N requests of seed S with a
few members damaged; `many` hundreds of connections at once. After each one the server has
to be alive, answer `/health` within HEALTH seconds and hold less than MEM bytes, and after
each part give a plain completion the same answer as before. A request may take TIME
seconds; an error status and an answer both pass, a 5xx or a dropped connection does not
(`http` and `slow` cases may be dropped).

Findings go to --out (default build/fuzz-server): the request and what the server printed.
Exits 1 with findings. Standard library only.
"""
import argparse
import copy
import json
import os
import random
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_file as gf  # noqa: E402

# The exact mode where a run names none (src/llm/auto.ail).
os.environ.setdefault("AIL_LLM_AUTO", "0")

TIME = 30
HEALTH = 5
MEM = 3 << 29
PLAIN = {"prompt": "hello the", "max_tokens": 8}
CHAT, TEXT = "/v1/chat/completions", "/v1/completions"
USER = [{"role": "user", "content": "hi"}]


class Server:
    def __init__(self, binary, model, log):
        self.args = [binary, "serve", model, "--http"]
        self.log = log
        self.p = None

    def start(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        with open(self.log, "wb") as f:
            self.p = subprocess.Popen(self.args + [f"127.0.0.1:{self.port}"], stdout=f, stderr=f, stdin=subprocess.DEVNULL)
        end = time.time() + 120
        while time.time() < end and self.p.poll() is None:
            if self.health(1):
                return
            time.sleep(0.1)
        raise SystemExit(f"the server does not start: {self.said()}")

    def stop(self):
        self.p.kill()
        self.p.wait()

    def said(self):
        with open(self.log, "rb") as f:
            return f.read()[-2000:].decode("utf-8", "replace")

    def health(self, limit):
        try:
            return self.send(request("GET", "/health"), limit)[0] == 200
        except OSError:
            return False

    def memory(self):
        try:
            with open(f"/proc/{self.p.pid}/status") as f:
                return int(re.search(r"VmRSS:\s+(\d+)", f.read()).group(1)) << 10
        except (OSError, AttributeError):
            return 0

    def connect(self, limit=TIME):
        return socket.create_connection(("127.0.0.1", self.port), timeout=limit)

    def send(self, raw, limit=TIME):
        """(status, body) of the answer to the bytes `raw`; status 0 for a closed connection."""
        end = time.time() + limit
        with self.connect(limit) as s:
            try:
                s.sendall(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass
            got = b""
            while True:
                s.settimeout(max(0.01, end - time.time()))
                try:
                    b = s.recv(1 << 16)
                except ConnectionResetError:
                    break
                if not b:
                    break
                got += b
        m = re.match(rb"HTTP/1\.1 (\d+)", got)
        return (int(m.group(1)) if m else 0), got.partition(b"\r\n\r\n")[2]


def request(method, path, body=b"", headers=()):
    if not isinstance(body, bytes):
        body = json.dumps(body).encode("utf-8", "surrogatepass")
    h = [f"{method} {path} HTTP/1.1", "Host: x", "Connection: close", f"Content-Length: {len(body)}", *headers]
    return "\r\n".join(h).encode() + b"\r\n\r\n" + body


def http_cases():
    """(name, bytes) of requests that are no proper HTTP."""
    ok = json.dumps(PLAIN).encode()
    head = b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nConnection: close\r\n"
    chunked = head + b"Transfer-Encoding: chunked\r\n\r\n"
    return [
        ("nothing but a line end", b"\r\n\r\n"),
        ("zero bytes", b"\0" * 5000),
        ("random bytes", random.Random(1).randbytes(5000) + b"\r\n\r\n"),
        ("a TLS hello", b"\x16\x03\x01\x02\x00\x01\x00\x01\xfc\x03\x03" + b"a" * 600 + b"\r\n\r\n"),
        ("no version", b"GET /health\r\n\r\n"),
        ("HTTP/9", b"GET /health HTTP/9.9\r\n\r\n"),
        ("HTTP/2 preface", b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n"),
        ("a long method", b"A" * 60000 + b" / HTTP/1.1\r\nHost: x\r\n\r\n"),
        ("a long path", b"GET /" + b"a" * 60000 + b" HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n"),
        ("a head without an end", b"GET / HTTP/1.1\r\n" + b"X: " + b"a" * 1000000),
        ("a head past the limit", b"GET / HTTP/1.1\r\nHost: x\r\nX: " + b"a" * 100000 + b"\r\n\r\n"),
        ("5000 headers", b"GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n" + b"".join(b"X%d: 1\r\n" % i for i in range(5000)) + b"\r\n"),
        ("a header with no colon", b"GET /health HTTP/1.1\r\nHost: x\r\nnonsense\r\n\r\n"),
        ("a header of bad UTF-8", b"GET /health HTTP/1.1\r\nHost: x\r\nX: \xff\xfe\r\nConnection: close\r\n\r\n"),
        ("a path of bad UTF-8", b"GET /\xff\xfe%ff%00%zz?a=%ff&&=&%=% HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n"),
        ("length -1", head + b"Content-Length: -1\r\n\r\n" + ok),
        ("length past 64 bits", head + b"Content-Length: 99999999999999999999999\r\n\r\n" + ok),
        ("length 2^63", head + b"Content-Length: 9223372036854775808\r\n\r\n" + ok),
        ("two lengths", head + b"Content-Length: 5\r\nContent-Length: 50\r\n\r\n" + ok),
        ("length and chunks", head + b"Content-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"),
        ("no length", head + b"\r\n" + ok),
        ("length shorter than the body", head + b"Content-Length: 5\r\n\r\n" + ok),
        ("a body past the limit", head + b"Content-Length: 17000000\r\n\r\n" + b" " * 17000000),
        ("a chunk of bad size", chunked + b"zz\r\nab\r\n0\r\n\r\n"),
        ("a chunk of size 2^64", chunked + b"ffffffffffffffffff\r\nab\r\n0\r\n\r\n"),
        ("a negative chunk", chunked + b"-5\r\nab\r\n0\r\n\r\n"),
        ("a chunk without its line end", chunked + b"2\r\nabcd\r\n0\r\n\r\n"),
        ("chunks past the limit", chunked + (b"100000\r\n" + b" " * 1048576 + b"\r\n") * 17 + b"0\r\n\r\n"),
        ("100000 chunks of one byte", chunked + b"1\r\n \r\n" * 100000 + b"0\r\n\r\n"),
        ("requests in one go", request("GET", "/health").replace(b"close", b"keep-alive") * 200 + request("GET", "/health")),
        ("a GET with a body", request("GET", TEXT, PLAIN)),
        ("another method", request("BREW", TEXT, PLAIN)),
        ("DELETE a route", request("DELETE", "/v1/models")),
        ("bad UTF-8 as a body", request("POST", TEXT, b"\xff\xfe\xfd" * 100)),
        ("no body", request("POST", CHAT)),
        ("gzip as the encoding", request("POST", TEXT, b"\x1f\x8b\x08\x00", ("Content-Encoding: gzip",))),
        ("a websocket", request("GET", "/", b"", ("Upgrade: websocket", "Sec-WebSocket-Key: x"))),
    ]


def deep(open_, n, close, core="1"):
    return (open_ * n + core + close * n).encode()


def schema(s, **more):
    return (CHAT, {"messages": USER, "max_tokens": 12, "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": s}}, **more})


def grammar(g):
    return (TEXT, {**PLAIN, "grammar": g})


def nested(n, leaf, wrap):
    for _ in range(n):
        leaf = wrap(leaf)
    return leaf


def wide(depth, width):
    if depth == 0:
        return {"type": "string"}
    return {"type": "object", "properties": {f"k{i}": wide(depth - 1, width) for i in range(width)}}


def tools(n, params):
    return [{"type": "function", "function": {"name": f"f{i}", "parameters": params}} for i in range(n)]


def json_cases():
    """(name, path, body) of requests made to hurt; a body is JSON or raw bytes."""
    obj = {"type": "object"}
    out = [
        ("arrays 100,000 deep", TEXT, deep("[", 100000, "]")),
        ("arrays 8,000,000 deep, open", TEXT, b"[" * 8000000),
        ("objects 100,000 deep", TEXT, deep('{"a":', 100000, "}")),
        ("a prompt 2,000 deep", TEXT, b'{"prompt":' + deep("[", 2000, "]") + b"}"),
        ("a long number", TEXT, b'{"prompt":"a","max_tokens":' + b"9" * 1000000 + b"}"),
        ("1e999", TEXT, b'{"prompt":"a","max_tokens":4,"temperature":1e999}'),
        ("-1e999", TEXT, b'{"prompt":"a","max_tokens":4,"temperature":-1e999}'),
        ("1e30 tokens", TEXT, b'{"prompt":"a","max_tokens":1e30}'),
        ("max_tokens 2^63", TEXT, b'{"prompt":"a","max_tokens":9223372036854775808}'),
        ("max_tokens 2^53", TEXT, {**PLAIN, "max_tokens": 1 << 53}),
        ("NaN", TEXT, b'{"prompt":"a","temperature":NaN}'),
        ("half an escape", TEXT, b'{"prompt":"\\ud800\\u12"}'),
        ("a lone surrogate", TEXT, b'{"prompt":"\\ud800 \\udc00 a","max_tokens":4}'),
        ("a zero byte", TEXT, b'{"prompt":"a\\u0000b","max_tokens":4}'),
        ("bad UTF-8 in a string", TEXT, b'{"prompt":"\xff\xfe\xe2\x82","max_tokens":4}'),
        ("text after the object", TEXT, b'{"prompt":"a","max_tokens":4}{"x":1}'),
        ("a million members", TEXT, b'{"prompt":"a","max_tokens":2' + b"".join(b',"k%d":1' % i for i in range(1000000)) + b"}"),
        ("a member 100,000 times", TEXT, b'{"prompt":"a"' + b',"max_tokens":2' * 100000 + b"}"),
        ("a list", TEXT, b"[]"),
        ("null", CHAT, b"null"),
        ("a prompt of 15 MB", TEXT, {**PLAIN, "prompt": "a" * 15000000}),
        ("a prompt of 15 MB of spaces", TEXT, {**PLAIN, "prompt": " " * 15000000}),
        ("a prompt of 5 MB of emoji", TEXT, {**PLAIN, "prompt": "🎉" * 1250000}),
        ("a tokenize of 15 MB", "/tokenize", {"content": "a" * 15000000}),
        ("a tokenize of 15 MB of digits", "/tokenize", {"content": "0123456789" * 1500000}),
        ("a tokenize of 7 MB of letters and points", "/tokenize", {"content": "a." * 3500000}),
        ("two million ids to text", "/detokenize", {"tokens": [1] * 2000000}),
        ("ids to text that are none", "/detokenize", {"tokens": [-1, 1 << 40, 1.5, None, "a"]}),
        ("a million token ids", TEXT, {"prompt": [1] * 1000000, "max_tokens": 2}),
        ("token ids that are none", TEXT, {"prompt": [-1], "max_tokens": 2}),
        ("a token id past the vocabulary", TEXT, {"prompt": [1 << 40], "max_tokens": 2}),
        ("a million stop strings", TEXT, {**PLAIN, "stop": ["zz%d" % i for i in range(1000000)]}),
        ("an empty stop string", TEXT, {**PLAIN, "stop": ["", ""]}),
        ("a long stop string", TEXT, {**PLAIN, "stop": "a" * 10000000}),
        ("logprobs 10^9", TEXT, {**PLAIN, "logprobs": 1000000000}),
        ("logprobs -1", TEXT, {**PLAIN, "logprobs": -1}),
        ("a bias on every token", TEXT, {**PLAIN, "logit_bias": [[i, -100] for i in range(200000)]}),
        ("a bias 1e999", TEXT, b'{"prompt":"a","max_tokens":4,"logit_bias":{"5":1e999,"6":-1e999}}'),
        ("a bias on tokens that are none", TEXT, {**PLAIN, "logit_bias": {"-1": 5, "99999999999": 5, "x": "y", "1.5": 2}}),
        ("every token banned", TEXT, {**PLAIN, "logit_bias": [[i, False] for i in range(200000)]}),
        ("draft ids that are none", TEXT, {**PLAIN, "draft_ids": [-1, 1 << 40]}),
        ("a million draft ids", TEXT, {**PLAIN, "draft_ids": [1] * 1000000}),
        ("a draft from /dev/zero", TEXT, {**PLAIN, "draft_files": ["/dev/zero"]}),
        ("a draft from a directory", TEXT, {**PLAIN, "draft_files": ["/", "", "\0"]}),
        ("a draft template", TEXT, {**PLAIN, "draft_template": "{{" * 100000}),
        ("a chat of 100,000 messages", CHAT, {"messages": USER * 100000, "max_tokens": 2}),
        ("a chat of no messages", CHAT, {"messages": [], "max_tokens": 2}),
        ("a chat of wrong types", CHAT, {"messages": [1, None, "a", [], {}], "max_tokens": 2}),
        ("a chat with contents of wrong types", CHAT, {"messages": [{"role": 5, "content": {"a": 1}}, {"role": "user", "content": [1, {"type": "image_url"}]}]}),
        ("contents 2,000 deep", CHAT, b'{"messages":[{"role":"user","content":' + deep("[", 2000, "]") + b"}]}"),
        ("tools 5,000 deep", CHAT, b'{"max_tokens":2,"messages":[{"role":"user","content":"a"}],"tools":[{"type":"function","function":{"name":"f","parameters":'
         + deep('{"a":', 5000, "}") + b"}}]}"),
        ("template variables 400 deep", CHAT, {"messages": USER, "max_tokens": 2, "chat_template_kwargs": {"x": nested(400, 1, lambda v: [v])}}),
        ("3,000 tools", CHAT, {"messages": USER, "max_tokens": 2, "tools": tools(3000, wide(1, 5))}),
        ("3,000 tools, one required", CHAT, {"messages": USER, "max_tokens": 2, "tool_choice": "required", "tools": tools(3000, wide(1, 5))}),
        ("tools of wrong types", CHAT, {"messages": USER, "max_tokens": 2, "tools": [1, {"function": 2}, {"function": {"name": 3, "parameters": 4}}], "tool_choice": "required"}),
        ("a tool choice of no tool", CHAT, {"messages": USER, "max_tokens": 2, "tools": tools(1, obj), "tool_choice": {"type": "function", "function": {"name": "zz"}}}),
        ("a template of its own", CHAT, {"messages": USER, "chat_template": "{% for i in range(100000) %}{% for j in range(100000) %}{% endfor %}{% endfor %}"}),
        ("sizes below zero", TEXT, {**PLAIN, "temperature": -5, "top_k": -7, "top_p": -1, "min_p": -2, "repeat_penalty": -1, "repeat_last_n": -5, "seed": -9}),
        ("huge sizes", TEXT, {**PLAIN, "temperature": 1e300, "top_k": 1 << 62, "top_p": 1e300, "min_p": 1e300, "repeat_penalty": 1e300, "repeat_last_n": 1 << 62,
                              "presence_penalty": 1e300, "frequency_penalty": 1e300, "seed": 1 << 62}),
        ("sizes near zero", TEXT, {**PLAIN, "temperature": 1e-320, "top_p": 1e-320, "min_p": 1e-320, "repeat_penalty": 1e-320}),
        ("a repeat penalty of zero", TEXT, {**PLAIN, "temperature": 1, "repeat_penalty": 0}),
        ("a repeat penalty of zero, greedy", TEXT, {**PLAIN, "temperature": 0, "repeat_penalty": 0}),
    ]
    schemas = [
        ("a schema 3,000 deep", nested(3000, {"type": "string"}, lambda s: {"type": "array", "items": s})),
        ("a schema of 6^6 members", wide(6, 6)),
        ("references that double 40 times", {"$ref": "#/$defs/a0", "$defs": {**{f"a{i}": {"type": "array", "prefixItems": [{"$ref": f"#/$defs/a{i + 1}"}] * 2} for i in range(40)},
                                                                            "a40": {"type": "null"}}}),
        ("allOf references that double 40 times", {"$ref": "#/$defs/a0", "$defs": {**{f"a{i}": {"allOf": [{"$ref": f"#/$defs/a{i + 1}"}] * 2} for i in range(40)}, "a40": obj}}),
        ("a reference to itself", {"$ref": "#"}),
        ("references in a ring", {"$ref": "#/$defs/a", "$defs": {"a": {"$ref": "#/$defs/b"}, "b": {"$ref": "#/$defs/a"}}}),
        ("allOf of itself", {"allOf": [{"$ref": "#"}, {"$ref": "#"}]}),
        ("anyOf of itself", {"anyOf": [{"$ref": "#"}, {"$ref": "#"}]}),
        ("a reference to nothing", {"$ref": "#/$defs/none"}),
        ("a reference to a page", {"$ref": "http://127.0.0.1:1/x.json"}),
        ("minItems 10^9", {"type": "array", "items": {"type": "integer"}, "minItems": 1000000000}),
        ("maxItems 10^9", {"type": "array", "items": {"type": "integer"}, "maxItems": 1000000000}),
        ("minItems past maxItems", {"type": "array", "items": {"type": "integer"}, "minItems": 5, "maxItems": 2}),
        ("minItems 2^62", {"type": "array", "items": obj, "minItems": 1 << 62}),
        ("minItems -5", {"type": "array", "items": obj, "minItems": -5, "maxItems": -7}),
        ("maxLength 10^9", {"type": "string", "maxLength": 1000000000}),
        ("minLength 50,000", {"type": "string", "minLength": 50000}),
        ("minLength 2^62", {"type": "string", "minLength": 1 << 62}),
        ("a range past 64 bits", {"type": "integer", "minimum": -1e300, "maximum": 1e300}),
        ("a range at the ends of 64 bits", {"type": "integer", "minimum": -(1 << 63), "exclusiveMaximum": (1 << 63) - 1}),
        ("an exclusive range at the ends", {"type": "integer", "exclusiveMinimum": (1 << 63) - 1, "exclusiveMaximum": -(1 << 63)}),
        ("100,000 values", {"enum": [f"value {i}" for i in range(100000)]}),
        ("no values", {"enum": []}),
        ("a value 2,000 deep", {"const": nested(400, 1, lambda v: [v])}),
        ("5,000 optional members", {"type": "object", "properties": {f"k{i}": {} for i in range(5000)}}),
        ("a pattern (a*)*", {"type": "string", "pattern": "^(a*)*$"}),
        ("a pattern ((a+)+)+b", {"type": "string", "pattern": "^((a+)+)+b$"}),
        ("a pattern a{1000}{1000}", {"type": "string", "pattern": "^((a{1000}){1000}){1000}$"}),
        ("a pattern a{0,999999999}", {"type": "string", "pattern": "^a{0,999999999}$"}),
        ("a pattern a{99999999999999999999}", {"type": "string", "pattern": "^a{99999999999999999999}$"}),
        ("a pattern of 20,000 brackets", {"type": "string", "pattern": "^" + "(" * 20000 + "a" + ")" * 20000 + "$"}),
        ("patterns that do not close", {"type": "string", "pattern": "^(a[b$"}),
        ("a pattern [z-a]", {"type": "string", "pattern": "^[z-a]{3}\\$"}),
        ("a pattern (a|a|a){500}", {"type": "string", "pattern": "^(a|a|a|a|a|a){500}$"}),
        ("a schema of wrong types", {"type": 5, "properties": 7, "items": "x", "enum": 3, "required": 1, "pattern": 9, "minLength": "a", "anyOf": 2, "$defs": 4}),
        ("a schema that is no object", 5),
        ("a format that is none", {"type": "string", "format": "nope"}),
        ("patternProperties", {"type": "object", "patternProperties": {"^(a*)*$": obj}, "additionalProperties": {"$ref": "#"}}),
    ]
    out += [(n, *schema(s)) for n, s in schemas]
    rows = "\n".join(f"r{i} ::= r{i + 1} r{i + 1}" for i in range(60))
    alts = "\n".join(f"r{i} ::= r{i + 1} | r{i + 1} | r{i + 1}" for i in range(40))
    out += [(n, *grammar(g)) for n, g in [
        ("a grammar of nothing", ""),
        ("no root", "a ::= \"x\""),
        ("root is itself", "root ::= root"),
        ("root starts with itself", "root ::= root \"a\" | \"a\""),
        ("root is itself or nothing", "root ::= root root | \"\""),
        ("empty loops", "root ::= (((\"\")*)*)*"),
        ("loops in loops", "root ::= ((([a-z]*)*)*)*"),
        ("rules that double 60 times", "root ::= r0\n" + rows + "\nr60 ::= \"a\""),
        ("empty rules that double 60 times", "root ::= r0\n" + rows + "\nr60 ::= \"\""),
        ("choices that triple 40 times", "root ::= r0\n" + alts + "\nr40 ::= \"a\" root | \"b\""),
        ("a repeat of 10^9", "root ::= \"a\"{1000000000}"),
        ("a repeat of repeats", "root ::= (((\"a\"{1000}){1000}){1000}){1000}"),
        ("a repeat past 64 bits", "root ::= \"a\"{99999999999999999999999}"),
        ("a repeat the wrong way", "root ::= \"a\"{5,2}"),
        ("20,000 brackets", "root ::= " + "(" * 20000 + "\"a\"" + ")" * 20000),
        ("20,000 rules", "root ::= r0\n" + "\n".join(f"r{i} ::= \"a\" r{i + 1}" for i in range(20000)) + "\nr20000 ::= \"b\""),
        ("a ring of 5,000 rules", "root ::= r0\n" + "\n".join(f"r{i} ::= r{i + 1} \"a\"" for i in range(5000)) + "\nr5000 ::= r0"),
        ("a class the wrong way", "root ::= [z-a]+"),
        ("a class of everything", "root ::= [^]+"),
        ("a class that does not close", "root ::= [a-"),
        ("a text that does not close", "root ::= \"a"),
        ("bad escapes", "root ::= \"\\x\\u12\\UFFFFFFFF\" [\\UFFFFFFFF-\\x00]"),
        ("ambiguous", "root ::= (\"a\" | \"aa\" | \"aaa\" | [a-z] | [a-z] [a-z] | [a-z]*)*"),
        ("balanced and ambiguous", "root ::= \"(\" root \")\" | root root | [a-z ]*"),
        ("a grammar of 10 MB", "root ::= \"" + "a" * 10000000 + "\""),
        ("a grammar of comments", "#" * 1000000 + "\nroot ::= \"a\""),
        ("token rules", "root ::= <[5]> !<[6]>"),
        ("a letter that is none", "root ::= [\\uD800-\\uDFFF]+"),
    ]]
    out += [("a grammar that is no text", TEXT, {**PLAIN, "grammar": 5}), ("a schema and a grammar", TEXT, {**PLAIN, "grammar": "root ::= \"a\"", "json_schema": obj}),
            ("a response format of none", CHAT, {"messages": USER, "response_format": {"type": "nope"}}), ("a response format of wrong type", CHAT, {"messages": USER, "response_format": 7})]
    out += [(f"{n}, streamed", p, {**b, "stream": True}) for n, p, b in out if isinstance(b, dict) and len(json.dumps(b)) < 3000]
    return out


VALUES = [None, True, False, 0, -1, 1, 2, 0.5, 1e-9, 1e30, -1e30, 1 << 31, 1 << 53, 1 << 62, "", "a", "\0", "é", "🎉" * 20, "x" * 3000, [], {}, [[]], [1], ["a"], {"a": 1}, [None], "required", "auto", "root ::= \"a\"*",
          "json_object", "json_schema", {"type": "object"}, {"type": "function", "function": {"name": "f"}}]


def bases():
    params = {"type": "object", "properties": {"city": {"type": "string", "maxLength": 9}, "n": {"type": "integer", "minimum": 3}}, "required": ["city"]}
    tool = {"type": "function", "function": {"name": "f", "description": "A call.", "parameters": params}}
    full = {"max_tokens": 6, "stream": False, "stop": ["zz"], "temperature": 0.7, "top_k": 20, "top_p": 0.9, "min_p": 0.05, "seed": 3, "repeat_penalty": 1.1,
            "repeat_last_n": 32, "presence_penalty": 0.5, "frequency_penalty": 0.5, "logit_bias": {"5": 1.0}, "ignore_eos": True, "sample_order": "hf"}
    chat = [{"role": "system", "content": "Be short."}, {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f", "arguments": "{\"city\": \"x\"}"}}]},
            {"role": "tool", "tool_call_id": "1", "content": "ok"}]
    return [
        (TEXT, {"prompt": "hello the", **full, "logprobs": 3}),
        (TEXT, {"prompt": "hello", "max_tokens": 6, "stop_line": True, "stop_block": False, "stepwise": False, "lookup": True, "draft": "the", "draft_ids": [5, 6], "helper": True}),
        (TEXT, {"prompt": "a", "max_tokens": 6, "grammar": "root ::= [a-z ]+ (\"x\" | \"yz\"){1,3}"}),
        (TEXT, {"prompt": "a", "max_tokens": 6, "json_schema": params}),
        (CHAT, {"messages": chat, **full, "logprobs": True, "top_logprobs": 2, "tools": [tool], "tool_choice": "auto"}),
        (CHAT, {"messages": USER, "max_tokens": 9, "tools": [tool], "tool_choice": "required", "chat_template_kwargs": {"enable_thinking": False}}),
        (CHAT, {"messages": USER, "max_tokens": 9, "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": params}}}),
        ("/tokenize", {"content": "hello", "add_special": True, "with_pieces": True}),
        ("/detokenize", {"tokens": [1, 2, 3]}),
        ("/apply-template", {"messages": chat, "tools": [tool]}),
    ]


EMBED, RERANK = "/v1/embeddings", "/v1/rerank"


def embed_bases():
    return [
        (EMBED, {"input": "hello the end", "encoding_format": "float", "model": "m"}),
        (EMBED, {"input": ["hello", "the end"], "encoding_format": "base64"}),
        (EMBED, {"input": [5, 6, 7]}),
        ("/embedding", {"content": ["hello", [5, "the", 6]], "embd_normalize": 2}),
        ("/tokenize", {"content": "hello", "add_special": True, "with_pieces": True}),
    ]


def rerank_bases():
    return [
        (RERANK, {"query": "hello", "documents": ["the end", {"text": "an"}, {"text": ["a", "b"]}], "top_n": 2, "model": "m"}),
        (RERANK, {"query": {"text": "hello"}, "texts": ["the", "end"], "return_text": True}),
    ]


def embed_cases():
    """(name, path, body): what an embedding model's server has to stand."""
    out = []
    for v in VALUES:
        out += [("input", EMBED, {"input": v}), ("input in a list", EMBED, {"input": [v]}), ("input beside a text", EMBED, {"input": ["a", v]}),
                ("content", "/embedding", {"content": v}), ("embd_normalize", "/embedding", {"content": "a b", "embd_normalize": v}),
                ("encoding_format", EMBED, {"input": "a", "encoding_format": v})]
    return out + [
        ("2 million texts", EMBED, {"input": ["a"] * 2000000}),
        ("a text of 8 MB", EMBED, {"input": "a " * 4000000}),
        ("3 million ids", EMBED, {"input": [5] * 3000000}),
        ("20,000 long texts", EMBED, {"input": ["the end " * 50] * 20000}),
        ("nested lists", EMBED, b'{"input": ' + b"[" * 100000 + b"]" * 100000 + b"}"),
    ]


def rerank_cases():
    out = []
    for v in VALUES:
        out += [("query", RERANK, {"query": v, "documents": ["a"]}), ("documents", RERANK, {"query": "a", "documents": v}),
                ("a document", RERANK, {"query": "a", "documents": [v, "b"]}), ("top_n", RERANK, {"query": "a", "documents": ["a", "b"], "top_n": v}),
                ("return_text", RERANK, {"query": "a", "texts": ["a", "b"], "return_text": v}), ("a document's text", RERANK, {"query": "a", "documents": [{"text": v}]})]
    return out + [
        ("2 million documents", RERANK, {"query": "a", "documents": ["a"] * 2000000}),
        ("a long query, a million documents", RERANK, {"query": "the end " * 100, "documents": ["a"] * 1000000}),
        ("a query of 8 MB", RERANK, {"query": "a " * 4000000, "documents": ["a"] * 1000}),
    ]


def places(v, at=()):
    out = [at]
    if isinstance(v, dict):
        for k in v:
            out += places(v[k], at + (k,))
    elif isinstance(v, list):
        for i in range(len(v)):
            out += places(v[i], at + (i,))
    return out


def damaged(seed, i, bases):
    """(path, bytes) of random request `i`."""
    r = random.Random(f"{seed}/{i}")
    path, body = copy.deepcopy(r.choice(bases))
    body["stream"] = r.random() < 0.3
    for _ in range(r.choice([1, 1, 2, 3])):
        at = r.choice(places(body)[1:] or [()])
        if not at:
            break
        box = body
        for k in at[:-1]:
            box = box[k]
        kind = r.random()
        if kind < 0.15:
            del box[at[-1]]
        elif kind < 0.25:
            box[at[-1]] = [box[at[-1]]] * r.choice([1, 2, 50])
        elif kind < 0.35:
            other = body
            for k in r.choice(places(body)):
                other = other[k]
            box[at[-1]] = copy.deepcopy(other)
        else:
            box[at[-1]] = copy.deepcopy(r.choice(VALUES))
    raw = json.dumps(body, ensure_ascii=r.random() < 0.5).encode("utf-8", "surrogatepass")
    if r.random() < 0.1:
        k = r.randrange(len(raw))
        raw = raw[:k] + r.choice([b"", b"\xff", b"\"", b"}", b"\\", bytes([r.randrange(256)])]) + raw[k + r.randrange(3):]
    return path, raw


class Run:
    def __init__(self, server, out, ask=(TEXT, PLAIN)):
        self.s = server
        self.ask = ask
        self.out = out
        self.found = 0
        self.plain = self.answer()

    def answer(self):
        status, body = self.s.send(request("POST", *self.ask))
        try:
            return status, json.loads(body)["choices"][0]["text"]
        except (ValueError, KeyError, IndexError, TypeError):
            return status, body[:300]

    def finding(self, name, why, raw):
        self.found += 1
        d = os.path.join(self.out, str(self.found))
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "request"), "wb") as f:
            f.write(raw)
        said = self.s.said()
        with open(os.path.join(d, "what.txt"), "w") as f:
            f.write(f"{name}\n{why}\n{said}\n")
        trap = re.search(r"trap\[.*", said)
        print(f"FINDING {self.found} {name}: {why}{' | ' + trap.group(0)[:200] if trap else ''}", flush=True)

    def check(self, name, raw):
        """Whether the server is well; a finding, and a new server, if not."""
        why = None
        if self.s.p.poll() is not None:
            why = f"the server ended ({self.s.p.returncode})"
        elif not self.s.health(HEALTH):
            time.sleep(0.2)
            why = "the server ended" if self.s.p.poll() is not None else f"no /health in {HEALTH} s"
        elif self.s.memory() > MEM:
            why = f"{self.s.memory() >> 20} MiB of memory"
        if why is None:
            return True
        self.finding(name, why, raw)
        self.s.stop()
        self.s.start()
        return False

    def same(self, part):
        try:
            got = self.answer()
        except OSError as e:
            got = e
        if got != self.plain:
            self.finding(f"after {part}", f"a plain completion gives {got!r}, before {self.plain!r}", b"")

    def one(self, name, raw, dropped=False):
        t = time.time()
        try:
            status, _ = self.s.send(raw)
            why = None
            if (status >= 500 and status != 505) or (status == 0 and not dropped):
                why = f"status {status}"
        except TimeoutError:
            why = None if dropped else f"no answer in {TIME} s"
        except OSError as e:
            why = f"{type(e).__name__}"
        took = time.time() - t
        if self.check(name, raw) and why:
            self.finding(name, why, raw)
            if why.startswith("no answer"):
                self.s.stop()
                self.s.start()
        if took > 5:
            print(f"  slow: {name} {took:.1f} s", flush=True)

    def paths(self):
        """What a request learns of the files of the server's machine: nothing."""
        got = {self.s.send(request("POST", TEXT, {**PLAIN, "draft_files": [p]})) for p in ("/etc/passwd", "/none/at/all", "/")}
        if len(got) != 1 or got.pop()[0] != 400:
            self.finding("draft_files", "the answer tells whether a path can be read", b"")

    def slow(self):
        """Connections that stall: the server has to answer the others meanwhile."""
        ok = request("POST", TEXT, PLAIN)
        big = request("POST", TEXT, {**PLAIN, "prompt": "hello the " * 20, "max_tokens": 4000, "ignore_eos": True, "stream": True, "logprobs": 20})
        plans = [
            ("300 connections that send nothing", 300, b"", None),
            ("300 heads without an end", 300, b"GET /health HTTP/1.1\r\nHost: x\r\nX: ", None),
            ("300 bodies that stop", 300, ok[:-5], None),
            ("50 bodies that stop after 1 MB", 50, request("POST", TEXT, b" " * 2000000)[:1000000], None),
            ("half-closed after the head", 50, ok[:-5], socket.SHUT_WR),
            ("half-closed after the request", 50, ok, socket.SHUT_WR),
            ("40 streams nobody reads", 40, big, None),
        ]
        for name, n, raw, half in plans:
            held = []
            try:
                for _ in range(n):
                    c = self.s.connect()
                    c.sendall(raw)
                    if half is not None:
                        c.shutdown(half)
                    held.append(c)
                t = time.time()
                try:
                    status, _ = self.s.send(ok)
                    if status != 200:
                        self.finding(name, f"another request meanwhile: status {status}", raw)
                except TimeoutError:
                    self.finding(name, f"another request meanwhile: no answer in {TIME} s", raw)
                print(f"  {name}: another request took {time.time() - t:.2f} s", flush=True)
            except OSError as e:
                self.finding(name, f"{type(e).__name__}", raw)
            finally:
                for c in held:
                    c.close()
            self.check(name, raw)
        for k in range(1, len(ok), 7):
            with self.s.connect() as c:
                c.sendall(ok[:k])
        with self.s.connect() as c:
            for b in ok:
                c.sendall(bytes([b]))
            c.settimeout(TIME)
            if not c.recv(100).startswith(b"HTTP/1.1 200"):
                self.finding("a request a byte at a time", "no answer", ok)
        # Clients that leave while their answers are made.
        for stream in (False, True):
            for k in range(40):
                with self.s.connect() as c:
                    c.sendall(request("POST", TEXT, {**PLAIN, "max_tokens": 200, "ignore_eos": True, "stream": stream}))
                    time.sleep(0.01 * (k % 5))
        self.check("clients that leave", b"")

    def many(self):
        """Hundreds of requests at once: each gets the answer it gets alone."""
        for n, limit in ((64, 60), (400, 120)):
            got = []
            raw = request("POST", *self.ask)

            def go():
                try:
                    status, body = self.s.send(raw, limit)
                    got.append((status, json.loads(body)["choices"][0]["text"] if self.ask[0] == TEXT else body[:300]))
                except (OSError, ValueError) as e:
                    got.append((type(e).__name__, ""))
            t = time.time()
            ts = [threading.Thread(target=go) for _ in range(n)]
            for x in ts:
                x.start()
            for x in ts:
                x.join()
            bad = [g for g in got if g != self.plain]
            print(f"  {n} at once: {time.time() - t:.1f} s, {self.s.memory() >> 20} MiB", flush=True)
            if bad:
                self.finding(f"{n} requests at once", f"{len(bad)} answers differ, first {bad[0]!r}", raw)
            self.check(f"{n} requests at once", raw)


def unread(o, tmp):
    """Long answers whose client reads nothing, or a little now and then, one after the
    other: another request has to be answered meanwhile. (cases, findings)."""
    model = os.path.join(tmp, "long.gguf")
    f = gf.small("qwen2")
    for e in f.meta:
        if e[0] == "qwen2.context_length":
            e[2] = 32768
    with open(model, "wb") as w:
        w.write(f.to_bytes())
    out = os.path.join(o.out, "unread")
    os.makedirs(out, exist_ok=True)
    s = Server(os.path.abspath(o.bin), model, os.path.join(out, "server.log"))
    s.start()
    long = {**PLAIN, "max_tokens": 20000, "ignore_eos": True, "stream": True, "logprobs": 20}
    plans = [("a stream", request("POST", TEXT, long)), ("a tokenization", request("POST", "/tokenize", {"content": "hello the " * 300000})),
             ("a rendered chat", request("POST", "/apply-template", {"messages": [{"role": "user", "content": "hello the " * 400000}]}))]
    ok, n = request("POST", TEXT, PLAIN), 0
    try:
        r = Run(s, out)
        for what, raw in plans:
            for some in (False, True):
                with socket.socket() as c:
                    c.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
                    c.connect(("127.0.0.1", s.port))
                    c.sendall(raw)
                    worst, end, read = 0, time.time() + 6, time.time()
                    while time.time() < end:
                        if some and time.time() > read + 1.5:
                            c.recv(30000)
                            read = time.time()
                        t = time.time()
                        try:
                            s.send(ok)
                        except OSError:
                            pass
                        worst = max(worst, time.time() - t)
                        time.sleep(0.02)
                name = f"{what} that its client reads {'slowly' if some else 'not at all'}"
                print(f"  {name}: the slowest other request took {worst:.2f} s", flush=True)
                if worst > 1.5:
                    r.finding(name, f"another request meanwhile took {worst:.1f} s", raw)
                r.check(name, raw)
                n += 1
        r.same("unread")
    finally:
        s.stop()
    return n, r.found


def encoders(o, tmp):
    """The same for the servers of an embedding model and of a reranker: (cases, findings)."""
    n = found = 0
    for name, pooling, ask, cases, some in (("embed", 3, embed_bases()[1], embed_cases(), embed_bases()), ("rerank", 4, rerank_bases()[0], rerank_cases(), rerank_bases())):
        print(name, flush=True)
        model = os.path.join(tmp, f"{name}.gguf")
        with open(model, "wb") as f:
            f.write(gf.small("qwen3", 8, pooling=pooling).to_bytes())
        out = os.path.join(o.out, name)
        os.makedirs(out, exist_ok=True)
        s = Server(os.path.abspath(o.bin), model, os.path.join(out, "server.log"))
        s.start()
        try:
            r = Run(s, out, ask)
            if r.plain[0] != 200:
                r.finding(name, f"a plain request gives {r.plain!r}", b"")
            for what, path, body in cases:
                if o.case in what:
                    r.one(what, request("POST", path, body))
                    n += 1
            r.same("the cases")
            for i in range(o.first, o.first + o.runs // 4):
                path, raw = damaged(o.seed, i, some)
                r.one(f"random {name} {o.seed}/{i}", request("POST", path, raw))
                n += 1
            r.same("random")
            r.many()
            n += 1
        finally:
            s.stop()
        found += r.found
    return n, found


def main():
    a = argparse.ArgumentParser()
    a.add_argument("bin")
    a.add_argument("model", nargs="?")
    a.add_argument("--runs", type=int, default=1000)
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--first", type=int, default=0)
    a.add_argument("--only")
    a.add_argument("--case", default="", help="only the cases of http and json whose name holds this")
    a.add_argument("--out", default="build/fuzz-server")
    o = a.parse_args()
    os.makedirs(o.out, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        model = o.model
        if model is None:
            model = os.path.join(tmp, "tiny.gguf")
            with open(model, "wb") as f:
                f.write(gf.small("qwen2").to_bytes())
        if o.only == "embed":
            n, found = encoders(o, tmp)
            print(f"{n} cases, {found} findings")
            sys.exit(1 if found else 0)
        if o.only == "unread":
            n, found = unread(o, tmp)
            print(f"{n} cases, {found} findings")
            sys.exit(1 if found else 0)
        s = Server(os.path.abspath(o.bin), model, os.path.join(o.out, "server.log"))
        s.start()
        try:
            r = Run(s, o.out)
            n = 0
            for part in [o.only] if o.only else ["http", "json", "slow", "random", "many"]:
                print(part, flush=True)
                if part == "http":
                    for name, raw in http_cases():
                        if o.case in name:
                            r.one(name, raw, dropped=True)
                            n += 1
                elif part == "json":
                    for name, path, body in json_cases():
                        if o.case in name:
                            r.one(name, request("POST", path, body))
                            n += 1
                    r.paths()
                    n += 1
                elif part == "random":
                    for i in range(o.first, o.first + o.runs):
                        path, raw = damaged(o.seed, i, bases())
                        r.one(f"random {o.seed}/{i}", request("POST", path, raw))
                        n += 1
                elif part == "slow":
                    r.slow()
                    n += 1
                else:
                    r.many()
                    n += 1
                r.same(part)
        finally:
            s.stop()
        found = r.found
        if not o.only and not o.model:
            for part in (unread, encoders):
                k, more = part(o, tmp)
                n, found = n + k, found + more
    print(f"{n} cases, {found} findings")
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()
