#!/usr/bin/env python3
"""Loads damaged model files and reports every load that does not end well.

    tools/fuzz/files.py BIN [--runs N] [--seed S] [--jobs N] [--base FILE.gguf...]
                        [--only gguf|bytes|dir] [--out DIR]
    tools/fuzz/files.py BIN --kept [--verbose]

Starts from small valid models made here (gguf_file.py: qwen2, llama and a mixture, in
several weight types, with byte-level and SentencePiece vocabularies; an MLX directory)
and from the --base files, damages one or a few places of each (lengths, counts, types,
shapes, offsets, settings, tokens, the chat template, JSON values, raw bytes, a cut) and
runs `info`, `gguf`, `tokenize`, `template` or a short generation on it. A run is a
finding when it traps, dies of a signal, takes over TIME seconds or over MEM bytes; an
error message of our own and an answer both pass, since damage can leave a file valid.

Run number I of seed S is the same file and command each time (`--runs 1 --first I`).
Findings go to --out (default build/fuzz), one of each trap site: the file, the command
and what it printed. --kept runs the inputs of cases.py instead, the smallest one of each
thing found so far, and checks each for its message. Exits 1
with findings. Standard library only.
"""
import argparse
import collections
import concurrent.futures
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_file as gf  # noqa: E402

TIME = 20
MEM = 1 << 30
INTS = [0, 1, 2, 3, 5, 7, 8, 31, 33, 255, 256, 65535, 65536, 1 << 20, (1 << 31) - 1, 1 << 31, (1 << 32) - 1, 1 << 32, 1 << 40,
        1 << 61, 1 << 62, (1 << 63) - 1, 1 << 63, (1 << 64) - 1, -1, -2, -7]
FLOATS = [0.0, -0.0, -1.0, 1.0, 1e-45, 1e-9, 1e30, -1e30, math.inf, -math.inf, math.nan]
TEXTS = ["", " ", "\0", "x", "é", "🎉", "a" * 5000, "%s", "../../x", "{{", "<|im_end|>", b"\xff\xfe", b"\xe2\x96", "general", "qwen2", "llama",
         "gemma3", "gpt2", "bert", "t5", "rwkv", "mamba", "none", "default", "-1", "9" * 40]
TEMPLATES = [
    "{% for m in messages %}", "{{", "{%", "{{ messages[99].content }}", "{{ messages[0]['x'].y.z }}", "{{ 1/0 }}", "{{ 1 // 0 }}", "{{ 1 % 0 }}",
    "{% macro f(x) %}{{ f(x) }}{% endmacro %}{{ f(1) }}", "{% for i in range(1000000000000) %}x{% endfor %}",
    "{% for i in range(100000) %}{% for j in range(100000) %}{% endfor %}{% endfor %}", "{{ 'x' * 100000000000 }}", "{{ 'x' * -1 }}",
    "{{ range(0, 9, 0) | list }}", "{{ 9223372036854775807 + 1 }}", "{{ -9223372036854775807 - 9 }}", "{{ 9999999999999999999999 }}", "{{ 9 ** 9 ** 9 ** 9 }}", "{{ 2 ** -1 }}",
    "{{ " + "(" * 20000 + "1" + ")" * 20000 + " }}", "{{ " + "[" * 5000 + "]" * 5000 + " }}", "{{ " + "not " * 50000 + "1 }}", "{{ " + "-" * 50000 + "1 }}",
    "{% if 1 %}" * 5000 + "{% endif %}" * 5000, "{% set ns = namespace() %}{% set ns.a = ns %}{{ ns }}{{ ns | tojson }}",
    "{% set l = [] %}{% set _ = l.append(l) %}{{ l }}", "{% set l = [1] %}{% for x in l %}{% set _ = l.append(x) %}{% endfor %}",
    "{% set ns = namespace(s='x') %}{% for i in range(60) %}{% set ns.s = ns.s + ns.s %}{% endfor %}{{ ns.s }}", "{{ messages[::0] }}", "{{ 'abc'[5:2:-1] }}",
    "{{ 'abc'[9223372036854775807:] }}", "{{ 'abc'[-9223372036854775808:] }}", "{{ 'a'.split('') }}", "{{ 'é'[0] }}{{ 'é🎉'[1:] }}", "{{ ''.join(5) }}", "{{ messages | tojson(indent=1000000000) }}",
    "{{ messages | tojson(indent=-5) }}", "{{ 'x'.ljust(99999999999) }}", "{{ 'x' | indent(99999999999) }}", "{{ raise_exception('no') }}", "{{ x.y }}", "{{ none.x }}", "{{ [] | first }}{{ [] | last }}{{ [] | max }}",
    "{{ strftime_now('%') }}{{ strftime_now('%Q%E') }}", "{{ 'a' ~ 1 ~ none ~ [1] ~ {'a': 1} }}", "{{ 1.5 | int }}{{ 'nan' | float | int }}", "{{ ('nan' | float) | round(999999999999) }}", "{{ 1e999 | int }}",
    "{% call f() %}{% endcall %}", "{% filter nope %}{% endfilter %}", "{% generation %}", "{# ", "{% raw %}", "{{ 'a' in 5 }}", "{{ 1 < 'a' }}", "{{ [1,'a'] | sort }}", "{{ 'x' | replace('', 'y') }}",
    "{{ caller() }}", "{{ loop.index }}", "{{ self.x() }}", "{% include 'x' %}", "{{ 'x'.format(1) }}", "{{ '%d' % 'x' }}", "{{ '\\ud800' }}{{ '\\x' }}", "{{ 'abc'.replace('', 'x', -1) }}",
]

# The architectures `embed` runs (src/llm/enc.ail).
ENCODERS = [b"bert", b"t5encoder", b"gemma-embedding", b"small-embed"]


def pick_value(rng, old):
    if isinstance(old, float):
        return rng.choice(FLOATS)
    if isinstance(old, int):
        return rng.choice([*INTS, old + 1, old - 1, old * 2, old // 2])
    if rng.random() < 0.5 and isinstance(old, str) and old:
        i = rng.randrange(len(old))
        return rng.choice([old[:i], old[i:], old[:i] + rng.choice("{}%()[]'\"\\|~é\0") + old[i:], old + old])
    return rng.choice(TEXTS)


def damage_gguf(rng, f):
    """Changes one part of the File `f`; says what."""
    kind = rng.choice(["set", "set", "set", "set", "type", "drop", "array", "array", "array", "arraylen", "template", "template",
                       "shape", "shape", "ttype", "offset", "tdrop", "tname", "tdata", "count", "dims", "align", "version", "key"])
    if kind in ("set", "type", "drop", "key", "array", "arraylen") and f.meta:
        arrays = kind.startswith("array")
        some = [x for x in f.meta if (x[1] == gf.ARR) == arrays or kind in ("type", "drop", "key")]
        if not some:
            return "nothing"
        e = rng.choice(some)
        if kind == "drop":
            f.meta.remove(e)
        elif kind == "key":
            f.meta.append([e[0], *rng.choice(f.meta)[1:]])
        elif kind == "type":
            t = rng.choice([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 1000])
            e[1] = t
            e[2] = "x" if t == 8 else [rng.choice([4, 5, 6, 8, 9, 13]), []] if t == 9 else 1
        elif kind == "set":
            e[2] = pick_value(rng, e[2])
        elif kind == "array":
            xs = e[2][1]
            for _ in range(rng.choice([1, 1, 3])):
                if xs:
                    i = rng.randrange(len(xs))
                    xs[i] = rng.choice([pick_value(rng, xs[i]), rng.choice(xs)])
        else:
            xs = e[2][1]
            how = rng.randrange(4)
            if how == 0:
                del xs[rng.randrange(len(xs) + 1):]
            elif how == 1 and xs:
                xs.extend(rng.choice(xs) for _ in range(rng.choice([1, 100])))
            elif how == 2:
                e[2].append(rng.choice(INTS))
            else:
                e[2][0] = rng.choice([0, 1, 4, 6, 7, 10, 12])
                e[2][1] = [1] * rng.choice([0, 1, len(xs)])
        return f"{kind} {e[0]} {str(e[2])[:60]}"
    if kind == "template":
        t = rng.choice(TEMPLATES)
        for e in f.meta:
            if e[0] == "tokenizer.chat_template":
                old = e[2] if isinstance(e[2], str) else ""
                e[1], e[2] = 8, t if rng.random() < 0.7 else pick_value(rng, old)
        return f"template {t[:60]}"
    if kind == "count":
        n = rng.choice(INTS)
        if rng.random() < 0.5:
            f.n_meta = n
        else:
            f.n_tensors = n
        return f"count {n}"
    if kind == "align":
        n = rng.choice(INTS)
        for e in f.meta:
            if e[0] == "general.alignment":
                e[1], e[2] = rng.choice([4, 10, 11, 6, 8]), n
                if e[1] == 8:
                    e[2] = "x"
        return f"align {n}"
    if kind == "version":
        f.version = rng.choice([0, 1, 2, 4, 1 << 24])
        return f"version {f.version}"
    if not f.tensors:
        return "nothing"
    t = rng.choice(f.tensors)
    if kind == "shape" and t[1]:
        i = rng.randrange(len(t[1]))
        how = rng.randrange(3)
        if how == 0:
            t[1][i] = pick_value(rng, t[1][i])
        elif how == 1:
            t[1].reverse()
        else:
            # Shapes that hold the same number of values.
            if t[1][i] % 2 == 0:
                t[1][i] //= 2
                t[1][rng.randrange(len(t[1]))] *= 2
    elif kind == "dims":
        t[1] = rng.choice([[], [0], t[1] + [1], t[1] + [2], [1] + t[1], t[1][:1], [1] * 1000, t[1] + [0]])
    elif kind == "ttype":
        t[2] = rng.choice([0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 24, 26, 27, 28, 30, 34, 35, 39, 40, 41, 42, 43, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 100, 101, 103, 111, 112, 114, 116, 117, 118, 122, 123, 124, 125, 126, 128, 129, 130, 131, 142, 143, 155, 999])
    elif kind == "offset":
        t[4:] = [rng.choice([*INTS, 1, 16, 64])]
    elif kind == "tdrop":
        f.tensors.remove(t)
    elif kind == "tname":
        t[0] = rng.choice([rng.choice(f.tensors)[0], "", "blk.0.x", "blk.99.attn_q.weight", t[0] + ".x"])
    elif kind == "tdata" and t[3]:
        b = bytearray(t[3])
        for _ in range(rng.choice([1, 20])):
            at = rng.randrange(len(b))
            b[at:at + 4] = rng.choice([b"\xff\xff\xff\xff", b"\0\0\0\0", b"\0\0\x80\x7f", b"\0\0\xc0\xff", b"\0\x7c\0\x7c"])
        t[3] = bytes(b[:len(t[3])])
    return f"{kind} {t[0]} {str(t[1])[:60]} type {t[2]} {t[4:]}"


def damage_bytes(rng, b, head):
    """Changes raw bytes among the first `head` of `b`, or cuts it."""
    b = bytearray(b or b"\0")
    kind = rng.choice(["cut", "flip", "flip", "int", "int", "insert", "delete", "copy"])
    at = rng.randrange(max(1, min(head, len(b))))
    if kind == "cut":
        del b[rng.choice([at, rng.randrange(len(b) + 1), rng.randrange(40)]):]
    elif kind == "flip":
        for _ in range(rng.choice([1, 1, 4, 30])):
            i = rng.randrange(max(1, min(head, len(b))))
            b[i] ^= 1 << rng.randrange(8)
    elif kind == "int":
        n = rng.choice([1, 2, 4, 8])
        b[at:at + n] = (rng.choice(INTS) & (1 << 8 * n) - 1).to_bytes(n, "little")
    elif kind == "insert":
        b[at:at] = rng.randbytes(rng.choice([1, 4, 8, 100]))
    elif kind == "delete":
        del b[at:at + rng.choice([1, 4, 8, 100])]
    else:
        b[at:at + 40] = b[(at * 7) % len(b):][:40]
    return bytes(b), f"{kind} at {at}"


def nodes(x, out):
    """Every (container, key) of the JSON value `x`."""
    if isinstance(x, (dict, list)):
        for k in (list(x) if isinstance(x, dict) else range(len(x))):
            out.append((x, k))
            nodes(x[k], out)
    return out


def deep(n):
    return "[" * n + "]" * n


def damage_json(rng, s):
    """The JSON text `s` with a value or its text changed."""
    if rng.random() < 0.25:
        b, what = damage_bytes(rng, s.encode(), len(s))
        return b, what
    x = json.loads(s)
    # Seldom an entry of a long list or vocabulary, which all are alike.
    where = nodes(x, [])
    top = [w for w in where if len(w[0]) < 60] or where
    at, k = rng.choice(top if rng.random() < 0.8 else where)
    how = rng.randrange(8)
    mark = None
    if how == 0:
        del at[k]
    elif how == 1:
        at[k] = rng.choice([None, True, False, [], {}, "", "x", 0, -1, 1.5, [[]], [None], {"a": 1}, [1, "x"]])
    elif how == 2 and not isinstance(at[k], (dict, list)):
        at[k] = pick_value(rng, at[k]) if at[k] is not None and not isinstance(at[k], bool) else 7
        if isinstance(at[k], bytes):
            at[k] = "\ud800"
        if isinstance(at[k], float) and not math.isfinite(at[k]):
            at[k] = 1e308
    elif how == 3:
        at[k] = mark = "@@"
    elif isinstance(at[k], (int, float, str)) and not isinstance(at[k], bool):
        v = pick_value(rng, at[k])
        at[k] = v if not isinstance(v, bytes) and not (isinstance(v, float) and not math.isfinite(v)) else 0
    elif isinstance(at[k], list) and at[k]:
        del at[k][rng.randrange(len(at[k])):]
    t = json.dumps(x)
    if mark:
        t = t.replace('"@@"', rng.choice([deep(200000), "1e400", "-1e400", "9" * 400, "01", "NaN", '"\\ud800"', '"\\u12"', "[" * 1000, '{"a":' * 1000, '"\0"']), 1)
    return t.encode("utf-8", "surrogatepass"), f"json {how} {str(k)[:40]}"


# The families of `mlx_dir`: qwen2 and Llama have a loader of their own, the others are read as GGUF.
MLX_KINDS = ["qwen2", "llama", "glm4", "starcoder2", "cohere", "cohere2", "exaone", "exaone4",
              "qwen3", "gemma2", "phi3", "hunyuan_v1_dense", "lfm2", "lfm3", "minimax_m3_vl", "olmo3", "seed_oss", "minimax_m2", "ernie4_5_moe",
             "flint", "nanbeige", "spark2_5", "mellum", "apertus", "qwen3_5_text", "prism_hadamard_qwen35"]
# What a matrix is made of: bits, one of MLX's small floats, or numbers of 16 bits (no quantization).
MLX_BITS = [4, 4, 8, 1, 2, 3, 5, 6, "mxfp4", "mxfp8", "nvfp4", "f16", "bf16"]

QK_NORMS = {"minimax_m3_vl": ("q_norm", "k_norm"), "qwen3": ("q_norm", "k_norm"), "hunyuan_v1_dense": ("query_layernorm", "key_layernorm"), "lfm2": ("q_layernorm", "k_layernorm"), "lfm3": ("q_norm", "k_norm"), "olmo3": ("q_norm", "k_norm"), "exaone4": ("q_norm", "k_norm"), "minimax_m2": ("q_norm", "k_norm"),
            "flint": ("q_norm", "k_norm"), "mellum": ("q_norm", "k_norm"), "apertus": ("q_norm", "k_norm"),
            "qwen3_5_text": ("q_norm", "k_norm"), "prism_hadamard_qwen35": ("q_norm", "k_norm")}


def spm_file():
    """A SentencePiece `tokenizer.model` of gguf_file.spm_vocab()'s 300 tokens."""
    def num(k, v):
        out = bytes([k << 3])
        while v > 127:
            out, v = out + bytes([v & 127 | 128]), v >> 7
        return out + bytes([v])

    def msg(k, b):
        return bytes([k << 3 | 2]) + num(0, len(b))[1:] + b
    toks, types, scores = gf.spm_vocab()
    return b"".join(msg(1, msg(1, t.encode()) + b"\x15" + struct.pack("<f", x) + num(3, ty)) for t, ty, x in zip(toks, types, scores)) + msg(2, num(3, 2)) + msg(3, num(3, 0))


def mlx_dir(seed=1, kind="qwen2", bits=4):
    """The files of a small MLX directory of `bits` bits or that kind of small floats:
    2 layers, 64 wide (256 for NVFP4)."""
    rng = random.Random(seed)
    dim, heads, kv, ffn = 256 if bits == "nvfp4" else 64, 4, 2, 128
    if bits == "nvfp4":
        ffn = 512
    toks, types, merges = gf.bpe_vocab()
    n = len(toks)
    ts = {}

    lfm = kind in ("lfm2", "lfm3")
    folded = kind == "prism_hadamard_qwen35"
    delta = folded or kind == "qwen3_5_text"

    def q(name, rows, cols, stack=(), loud=False):
        if folded:
            # Each matrix with the signs its input is turned with (src/llm/mlx_fold.ail).
            ts[name + ".signs"] = ("F32", [cols], b"".join(struct.pack("<f", -1.0 if i % 3 == 0 else 1.0) for i in range(cols)))
        if bits in ("f16", "bf16"):
            some = (b"\0\x2e", b"\0\xae", b"\0\x30") if bits == "f16" else (b"\0\x3e", b"\0\xbe", b"\x80\x3d")
            ts[name + ".weight"] = (bits.upper(), [*stack, rows, cols], b"".join(rng.choices(some, k=math.prod(stack) * rows * cols)))
            return
        if isinstance(bits, str):
            wide = 8 if bits == "mxfp8" else 4
            n = math.prod(stack) * rows
            data = rng.randbytes(n * cols * wide // 8)
            if wide == 8:
                data = bytes(b & 0xB7 for b in data)
            per, at = (16, 24) if bits == "nvfp4" else (32, 124)
            ts[name + ".weight"] = ("U32", [*stack, rows, cols * wide // 32], data)
            ts[name + ".scales"] = ("U8", [*stack, rows, cols // per], bytes(at + rng.randrange(4) for _ in range(n * cols // per)))
            return
        if loud:
            # Scales of 32 bits among others of 16 (src/llm/mlx_loud.ail).
            ts[name + ".weight"] = ("U32", [rows, cols * bits // 32], rng.randbytes(rows * cols * bits // 8))
            for k, v in (("scales", 0.02), ("biases", -0.15)):
                ts[f"{name}.{k}"] = ("F32", [rows, cols // 64], struct.pack("<f", v) * (rows * cols // 64))
            return
        if stack:
            n = math.prod(stack) * rows
            ts[name + ".weight"] = ("U32", [*stack, rows, cols * bits // 32], rng.randbytes(n * cols * bits // 8))
            for k, v in (("scales", 0.02), ("biases", -0.15)):
                ts[f"{name}.{k}"] = ("F16", [*stack, rows, cols // 64], struct.pack("<e", v) * (n * cols // 64))
            return
        ts[name + ".weight"] = ("U32", [rows, cols * bits // 32], rng.randbytes(rows * cols * bits // 8))
        for k, v in (("scales", 0.02), ("biases", -0.15)):
            ts[f"{name}.{k}"] = ("F16", [rows, cols // 64], struct.pack("<e", v) * (rows * cols // 64))

    def vec(name, m, v):
        one = struct.pack("<f", v)[2:] if bits == "bf16" else struct.pack("<e", v)
        ts[name] = ("BF16" if bits == "bf16" else "F16", m if isinstance(m, list) else [m], one * (math.prod(m) if isinstance(m, list) else m))

    m3 = kind == "minimax_m3_vl"
    flint, apertus, spark = kind == "flint", kind == "apertus", kind == "spark2_5"
    ernie, m2 = kind == "ernie4_5_moe", kind == "minimax_m2"
    glm4, star, cohere, exaone = kind == "glm4", kind == "starcoder2", kind in ("cohere", "cohere2"), kind == "exaone"
    one = 0.0 if kind == "gemma2" or m3 else 1.0
    q("model.embedding" if spark else "model.embed_tokens", n, dim)
    vec("model.embedding_norm.weight" if lfm else "model.norm.weight", dim, one)
    for i in range(2):
        p = f"model.layers.{i}"
        if lfm:
            norms = ["operator_norm", "ffn_norm"] + (["post_operator_norm", "post_ffn_norm"] if kind == "lfm3" else [])
        elif kind == "gemma2":
            norms = ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"]
        elif glm4:
            norms = ["input_layernorm", "post_attention_layernorm", "post_self_attn_layernorm", "post_mlp_layernorm"]
        elif cohere:
            norms = ["input_layernorm"]
        elif kind in ("olmo3", "exaone4"):
            norms = ["post_attention_layernorm", "post_feedforward_layernorm"]
        elif apertus:
            norms = ["attention_layernorm", "feedforward_layernorm"]
        else:
            norms = ["input_layernorm", "post_attention_layernorm"]
        for x in norms:
            vec(f"{p}.{x}.weight", dim, one)
            if star:
                vec(f"{p}.{x}.bias", dim, 0.1)
        if lfm and i == 0:
            q(f"{p}.conv.in_proj", 3 * dim, dim)
            q(f"{p}.conv.out_proj", dim, dim)
            vec(f"{p}.conv.conv.weight", [dim, 3, 1], 0.3)
        elif delta and i == 0:
            s = f"{p}.linear_attn"
            for k, rows in (("in_proj_qkv", 3 * dim), ("in_proj_z", dim), ("out_proj", dim)):
                q(f"{s}.{k}", rows, dim)
            for k in ("in_proj_a", "in_proj_b"):
                if folded:
                    ts[f"{s}.{k}.weight"] = ("F32", [2, dim], b"".join(struct.pack("<f", rng.uniform(-0.2, 0.2)) for _ in range(2 * dim)))
                else:
                    q(f"{s}.{k}", 2, dim)
            vec(f"{s}.conv1d.weight", [3 * dim, 4, 1], 0.25)
            vec(f"{s}.norm.weight", dim // 2, one)
            vec(f"{s}.dt_bias", 2, 0.1)
            vec(f"{s}.A_log", 2, 0.5)
        else:
            if kind == "phi3" or spark:
                q(f"{p}.self_attn." + ("q_k_v_proj" if spark else "qkv_proj"), 2 * dim, dim)
            else:
                for k, rows in (("q", 2 * dim if delta else dim), ("k", dim // 2), ("v", dim // 2)):
                    q(f"{p}.self_attn.{k}_proj", rows, dim)
                    if kind == "qwen2" or star:
                        vec(f"{p}.self_attn.{k}_proj.bias", rows, 0.1)
            q(f"{p}.self_attn." + ("out_proj" if lfm or spark else "o_proj"), dim, dim)
            if kind == "lfm3":
                q(f"{p}.self_attn.gate_proj", dim, dim)
            if spark:
                q(f"{p}.self_attn.g_proj", heads, dim)
            if flint:
                vec(f"{p}.self_attn.softmax_offset", heads, 0.5)
            for x in QK_NORMS.get(kind, ()):
                wide = kind in ("olmo3", "minimax_m2")
                vec(f"{p}.self_attn.{x}.weight", (dim if x[0] == "q" else dim // 2) if wide else dim // heads, 0.0 if m3 else 1.0)
            if m3 and i == 1:
                for k, rows in (("q", 2 * 16), ("k", 16)):
                    q(f"{p}.self_attn.index_{k}_proj", rows, dim)
                    vec(f"{p}.self_attn.index_{k}_norm.weight", 16, 0.0)
        if m3 and i == 1:
            s = f"{p}.block_sparse_moe"
            q(f"{s}.gate", 4, dim)
            vec(f"{s}.e_score_correction_bias", 4, 0.1)
            for k, rows, cols in (("gate", ffn, dim), ("up", ffn, dim), ("down", dim, ffn)):
                q(f"{s}.switch_mlp.{k}_proj", rows, cols, (4,))
                q(f"{s}.shared_experts.{k}_proj", rows, cols)
            continue
        if apertus:
            for k, v in (("alpha_n", 0.3), ("alpha_p", 0.2), ("beta", 0.5), ("eps", -0.1)):
                vec(f"{p}.mlp.act_fn.{k}", 1, v)
        if m2 or kind == "mellum" or (ernie or flint) and i == 1:
            s = f"{p}.block_sparse_moe" if m2 else f"{p}.mlp"
            q(f"{s}.gate", 4, dim, loud=m2)
            if flint:
                vec(f"{s}.expert_bias", 4, 0.1)
            for k, rows, cols in (("gate", ffn, dim), ("up", ffn, dim), ("down", dim, ffn)):
                q(f"{s}.switch_mlp.{k}_proj", rows, cols, (4,))
                if ernie or flint:
                    q(f"{s}.shared_expert" + ("s" if ernie else "") + f".{k}_proj", rows, cols)
            continue
        if star:
            for k, rows, cols in (("c_fc", ffn, dim), ("c_proj", dim, ffn)):
                q(f"{p}.mlp.{k}", rows, cols)
                vec(f"{p}.mlp.{k}.bias", rows, 0.1)
            continue
        if kind == "phi3" or glm4:
            q(f"{p}.mlp.gate_up_proj", 2 * ffn, dim)
        elif not apertus:
            q(f"{p}.feed_forward.w1" if lfm else f"{p}.mlp.gate_proj", ffn, dim)
        if kind != "phi3" and not glm4:
            q(f"{p}.feed_forward.w3" if lfm else f"{p}.mlp.up_proj", ffn, dim)
        q(f"{p}.feed_forward.w2" if lfm else f"{p}.mlp.down_proj", dim, ffn)
    if star:
        vec("model.norm.bias", dim, 0.1)
        for i in range(2):
            vec(f"model.layers.{i}.self_attn.o_proj.bias", dim, 0.1)
    if exaone:
        # Names of its own (src/llm/mlx_older.ail).
        for a, b in (("model.embed_tokens", "transformer.wte"), ("model.norm", "transformer.ln_f"), ("model.layers.", "transformer.h."),
                     (".self_attn.o_proj", ".attn.attention.out_proj"), (".self_attn.", ".attn.attention."), (".input_layernorm", ".ln_1"),
                     (".post_attention_layernorm", ".ln_2"), (".mlp.gate_proj", ".mlp.c_fc_0"), (".mlp.up_proj", ".mlp.c_fc_1"), (".mlp.down_proj", ".mlp.c_proj")):
            ts = {k.replace(a, b): v for k, v in ts.items()}
    head, body = {"__metadata__": {"format": "mlx"}}, b""
    for k, (ty, shape, b) in ts.items():
        head[k] = {"dtype": ty, "shape": shape, "data_offsets": [len(body), len(body) + len(b)]}
        body += b
    config = {"model_type": kind, "architectures": ["Qwen2ForCausalLM"], "hidden_size": dim, "num_hidden_layers": 2, "intermediate_size": ffn,
              "num_attention_heads": heads, "num_key_value_heads": kv, "vocab_size": n, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
              "max_position_embeddings": 512, "tie_word_embeddings": True, "eos_token_id": toks.index("<|im_end|>"), "torch_dtype": "bfloat16",
              "quantization": {"group_size": 32, "bits": 4, "mode": bits} if isinstance(bits, str) else {"group_size": 64, "bits": bits}}
    if bits in ("f16", "bf16"):
        del config["quantization"]
    if m3:
        config.update(head_dim=dim // heads, rotary_dim=8, dense_intermediate_size=ffn, num_local_experts=4, num_experts_per_tok=2, moe_layer_freq=[0, 1],
                      sparse_attention_config={"sparse_index_dim": 16, "sparse_num_index_heads": 2, "sparse_topk_blocks": 1, "sparse_block_size": 2,
                                               "sparse_local_block": 1, "sparse_attention_freq": [0, 1]})
        config = {"model_type": kind, "text_config": config, **{k: config[k] for k in ("quantization",) if k in config}}
    if kind == "olmo3":
        config.update(sliding_window=4, layer_types=["sliding_attention", "full_attention"])
    if m2:
        config.update(num_local_experts=4, num_experts_per_tok=2, rotary_dim=8, head_dim=dim // heads)
    if ernie:
        config.update(moe_num_experts=4, moe_k=2, moe_layer_start_index=1, moe_layer_end_index=1, moe_layer_interval=1, moe_intermediate_size=ffn, moe_num_shared_experts=1)
    if kind == "gemma2":
        config.update(head_dim=dim // heads, query_pre_attn_scalar=16, sliding_window=64, attn_logit_softcapping=50.0, final_logit_softcapping=30.0)
    if kind == "hunyuan_v1_dense":
        config.update(head_dim=dim // heads, use_qk_norm=True, rope_scaling={"type": "dynamic", "alpha": 1000.0, "factor": 1.0})
    if kind == "phi3":
        config.update(original_max_position_embeddings=128, rope_scaling={"type": "longrope", "short_factor": [1.0] * (dim // heads // 2), "long_factor": [2.0] * (dim // heads // 2)})
    if lfm:
        config.update(layer_types=["conv", "full_attention"], block_ff_dim=192, block_auto_adjust_ff_dim=True, block_ffn_dim_multiplier=1.0,
                      block_multiple_of=64, conv_L_cache=3, norm_eps=1e-5)
    if kind == "lfm3":
        config.update(intermediate_size=ffn, layer_types=["conv", "sliding_attention"], sliding_window=4, conv_L_cache=3,
                      rope_parameters={"full_attention": {"rope_theta": 1e6, "partial_rotary_factor": 0.5}, "sliding_attention": {"rope_theta": 1e4}})
    window = {"sliding_window": 4, "layer_types": ["sliding_attention", "full_attention"]}
    if flint:
        config.update(window, head_dim=dim // heads, mlp_only_layers=[0], no_rope_layer_indices=[1], num_experts=4, num_experts_per_tok=2,
                      moe_intermediate_size=ffn, shared_expert_intermediate_size=ffn, router_score_function="sigmoid", softmax_type="learnable")
    if delta:
        config.update(head_dim=dim // heads, linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=dim // 2, linear_value_head_dim=dim // 2,
                      linear_conv_kernel_dim=4, full_attention_interval=2, layer_types=["linear_attention", "full_attention"],
                      rope_parameters={"rope_theta": 1e4, "partial_rotary_factor": 0.5, "mrope_section": [2, 1, 1], "rope_type": "default"})
    if folded:
        config.update(schema_version=2, modules=[{"block": 32}, {"block": 32}])
    if kind == "nanbeige":
        config.update(num_loops=2, skip_loop_final_norm=False)
    if spark:
        config.update(window, head_dim=dim // heads, hidden_act="gelu",
                      rope_parameters={"full_attention": {"rope_theta": 5e6, "partial_rotary_factor": 0.5}, "sliding_attention": {"rope_theta": 1e4}})
    if kind == "mellum":
        config.update(window, head_dim=dim // heads, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=ffn, mlp_layer_types=["sparse", "sparse"],
                      rope_parameters={"full_attention": {"rope_type": "yarn", "factor": 16.0, "rope_theta": 5e5, "original_max_position_embeddings": 128,
                                                          "attention_factor": 1.2772588722239782}, "sliding_attention": {"rope_theta": 5e5}})
    if star:
        config.update(use_bias=True, hidden_act="gelu_pytorch_tanh")
    if cohere:
        config.update(logit_scale=0.0625, layer_norm_eps=1e-5)
    if kind == "cohere2":
        config.update(head_dim=dim // heads, sliding_window=4, sliding_window_pattern=2)
    if kind == "exaone4":
        config.update(head_dim=dim // heads, sliding_window=4, sliding_window_pattern="LG")
    if exaone:
        config.update(activation_function="silu", num_layers=config.pop("num_hidden_layers"), layer_norm_epsilon=config.pop("rms_norm_eps"))
    if apertus:
        config.update(hidden_act="xielu", qk_norm=True, post_norm=False,
                      rope_scaling={"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 128})
    special = [{"id": i, "content": t, "special": types[i] == 3, "normalized": False, "lstrip": False, "rstrip": False, "single_word": False}
               for i, t in enumerate(toks) if types[i] != 1]
    tj = {"version": "1.0", "added_tokens": special, "normalizer": {"type": "NFC"},
          "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": True},
          "post_processor": None, "decoder": {"type": "ByteLevel"},
          "model": {"type": "BPE", "vocab": {t: i for i, t in enumerate(toks) if types[i] == 1}, "merges": merges}}
    return {"config.json": json.dumps(config), **({"tokenizer.model": spm_file()} if ernie else {"tokenizer.json": json.dumps(tj)}),
            "tokenizer_config.json": json.dumps({"eos_token": "<|im_end|>", "bos_token": None, "chat_template": gf.CHAT}),
            "generation_config.json": json.dumps({"temperature": 0.7, "top_p": 0.8, "top_k": 20, "eos_token_id": [n - 1, 3]}),
            "head": json.dumps(head), "body": body}


def write_dir(d, files):
    os.makedirs(d, exist_ok=True)
    head = files["head"] if isinstance(files["head"], bytes) else files["head"].encode()
    head += b" " * (-len(head) % 8)
    for k, v in files.items():
        if k not in ("head", "body", "n"):
            with open(f"{d}/{k}", "wb") as f:
                f.write(v if isinstance(v, bytes) else v.encode())
    with open(f"{d}/model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", files.get("n", len(head)) & (1 << 64) - 1) + head + files["body"])


def run(cmd, work, stdin=None):
    """(what went wrong or "", output) of one run of `cmd`."""
    env = dict(os.environ, XDG_CACHE_HOME=f"{work}/cache", TMPDIR=f"{work}/tmp", AIL_THREADS="2")
    os.makedirs(f"{work}/tmp", exist_ok=True)
    out = open(f"{work}/out", "w+b")
    p = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
    t0, why = time.time(), ""
    while True:
        try:
            p.wait(0.02 if time.time() - t0 < 1 else 0.1)
            break
        except subprocess.TimeoutExpired:
            pass
        try:
            with open(f"/proc/{p.pid}/statm") as f:
                rss = int(f.read().split()[1]) * 4096
        except (OSError, IndexError):
            rss = 0
        size = out.seek(0, 2)
        if rss > MEM or size > MEM or time.time() - t0 > TIME:
            why = f"over {MEM >> 20} MiB of memory" if rss > MEM else "endless output" if size > MEM else f"over {TIME} s"
            p.kill()
            p.wait()
            break
    out.seek(0)
    text = out.read(1 << 20).decode("utf-8", "replace")
    out.close()
    if not why:
        if p.returncode < 0:
            why = f"signal {-p.returncode}"
        elif m := re.search(r"trap\[[^\]]*\]", text):
            why = m.group()
        elif p.returncode not in (0, 1, 2):
            why = f"exit {p.returncode}"
    return why, text


def site(why, text):
    """What tells one finding from another: the kind and the innermost line of ours."""
    m = re.search(r"(src/\S+?:\d+)", text)
    return f"{why} {m.group(1) if m else ''}".strip()


def commands(rng, model, words):
    c = rng.choice(["info", "gguf", "tokenize", "template", "run", "run", "run", "act8", "kv8", "chat"])
    if c == "gguf" and not model.endswith(".gguf"):
        c = "run"
    return {"info": ["info", model], "gguf": ["gguf", model], "tokenize": ["tokenize", model, words], "template": ["template", model],
            "run": [model, "hello the end", "-n", "3"], "act8": [model, "hello the end", "-n", "3", "--act", "8"],
            "kv8": [model, "hello the end", "-n", "3", "--kv", "i8"],
            "chat": [model, "hello", "-n", "3", "--chat", "--sample"]}[c]


def one(a, bases, i, work):
    """Run number `i`: (site or "", what was damaged, command, output)."""
    rng = random.Random(f"{a.seed}/{i}")
    kind = a.only or rng.choice(["gguf", "gguf", "gguf", "bytes", "dir"])
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    words = f"{work}/words.txt"
    with open(words, "w") as f:
        f.write("hello the end, 123 naïve 日本 🎉\n<|im_start|>x<|im_end|>  \t")
    did = []
    if kind == "dir":
        family, bits = rng.choice(MLX_KINDS), rng.choice(MLX_BITS)
        files = mlx_dir(1, family, bits)
        did.append(f"{family} {bits} bits")
        for _ in range(rng.choice([1, 1, 2])):
            k = rng.choice(["config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "head", "head", "body", "n"])
            if k == "n":
                files["n"] = rng.choice(INTS)
                did.append(f"n {files['n']}")
            elif k == "body":
                files[k], w = damage_bytes(rng, files[k], len(files[k]))
                did.append(f"body {w}")
            else:
                k = k if k in files else "tokenizer.model"
                s = files[k]
                files[k], w = damage_bytes(rng, s, len(s)) if isinstance(s, bytes) else damage_json(rng, s)
                did.append(f"{k} {w}")
        model = f"{work}/model"
        write_dir(model, files)
    else:
        name = rng.choice(sorted(bases))
        did.append(name)
        if kind == "bytes":
            b = bases[name]
            b, w = damage_bytes(rng, b, rng.choice([200, 2000, 20000]))
            did.append(w)
        else:
            f = gf.parse(bases[name])
            for _ in range(rng.choice([1, 1, 1, 2, 4])):
                did.append(damage_gguf(rng, f))
            b = f.to_bytes()
        model = f"{work}/model.gguf"
        with open(model, "wb") as f:
            f.write(b)
    cmd = commands(rng, model, words)
    if kind != "dir" and any(e in bases[name][:400] for e in ENCODERS):
        cmd = rng.choice([["embed", model, "hello the end", *rng.choice([[], ["--pooling", "cls"], ["--raw"], ["--exact"]])],
                          ["rerank", model, "the end", "hello the end\nan", *rng.choice([[], ["--exact"]])]])
    why, text = run([a.bin, *cmd], work)
    return (site(why, text) if why else ""), "; ".join(did), cmd, text


def kept(a, tmp):
    """Runs every input of cases.py: the smallest one of each finding."""
    import cases
    bad = 0
    for name, make, want in cases.FILES:
        x = make()
        path = f"{tmp}/model" + (".gguf" if isinstance(x, bytes) else "")
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        if isinstance(x, bytes):
            with open(path, "wb") as f:
                f.write(x)
        else:
            write_dir(path, x)
        texts, why = "", ""
        for c in ([path, "hello the end", "-n", "3"], [path, "hello the end", "-n", "3", "--act", "8"], [path, "hello", "-n", "3", "--chat", "--sample"]):
            w, t = run([a.bin, *c], tmp)
            texts += t
            why = why or (site(w, t) if w else "")
        if not why and want not in texts:
            why = f"no message with {want!r}: {texts[-200:]}"
        if why:
            bad += 1
            print(f"{name}: {why}")
        elif a.verbose:
            print(f"{name}: {next((ln for ln in texts.splitlines() if want and want in ln), 'an answer').replace(path, 'model')[:200]}")
    print(f"files.py: {len(cases.FILES) - bad} of {len(cases.FILES)} kept inputs end well")
    return bad


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bin")
    p.add_argument("--runs", type=int, default=2000)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--seed", default="1")
    p.add_argument("--jobs", type=int, default=os.cpu_count())
    p.add_argument("--base", nargs="*", default=[])
    p.add_argument("--only", choices=["gguf", "bytes", "dir"])
    p.add_argument("--kept", action="store_true")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--out", default="build/fuzz")
    a = p.parse_args()
    a.bin = os.path.abspath(a.bin)
    tmp = tempfile.mkdtemp(prefix="ail-fuzz-", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
    try:
        if a.kept:
            sys.exit(1 if kept(a, tmp) else 0)
        bases = {"qwen2-f32": gf.small(), "qwen2-q4_0": gf.small(ty=2), "qwen2-q8_0": gf.small(ty=8), "llama-spm": gf.small("llama", 8, spm=True),
                 "moe-q4_0": gf.small("qwen3moe", 2, moe=True), "qwen2-q4_k": gf.small(ty=12), "qwen2-rocm4": gf.small(ty=101), "qwen2-rocm4_2": gf.small(ty=100),
                 "qwen2-rocm8": gf.small(ty=103),
                 "moe-atx4": gf.small("qwen3moe", 117, moe=True), "qwen3-atx6": gf.small("qwen3", 131), "qwen3-atx2h": gf.small("qwen3", 155),
                 "qwen3-atx25": gf.small("qwen3", 118), "qwen3-atx2": gf.small("qwen3", 128), "qwen3-atx3-woven": gf.small("qwen3", 111),
                 "rank-q8_0": gf.small("qwen3", 8, pooling=4), "embed-f16": gf.small("qwen3", 1, pooling=3),
                 "qwen2-ptq1": gf.small(ty=143), "qwen2-pq2": gf.small(ty=142),
                 "qwen3-fitq2": gf.small("qwen3", 58), "qwen3-fitq5": gf.small("qwen3", 63), "qwen3-vtq35": gf.small("qwen3", 67),
                 "moe-vtq4": gf.small("qwen3moe", 68, moe=True), "moe-fitq35": gf.small("qwen3moe", 61, moe=True)}
        bases = {k: v.to_bytes() for k, v in bases.items()}
        for f in a.base:
            with open(f, "rb") as h:
                bases[os.path.basename(f)] = h.read()
        os.makedirs(a.out, exist_ok=True)
        found = collections.Counter()
        lock = threading.Lock()

        def job(i):
            work = f"{tmp}/{threading.get_ident()}"
            s, did, cmd, text = one(a, bases, i, work)
            if not s:
                return
            with lock:
                found[s] += 1
                if found[s] > 1:
                    return
                d = f"{a.out}/{re.sub(r'[^A-Za-z0-9.]+', '_', s)}"
                shutil.rmtree(d, ignore_errors=True)
                shutil.copytree(work, d, ignore=shutil.ignore_patterns("cache", "tmp"))
                with open(f"{d}/what.txt", "w") as f:
                    f.write(f"run {i} seed {a.seed}\n{did}\n{' '.join(cmd).replace(work, d)}\n{text[-3000:]}")
                print(f"{i}: {s}\n    {did[:200]}  [{cmd[0] if not cmd[0].startswith('/') else 'run'}]", flush=True)

        with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
            list(pool.map(job, range(a.first, a.first + a.runs)))
        print(f"files.py: {a.runs - sum(found.values())} of {a.runs} runs end well, {len(found)} different findings")
        for s, n in found.most_common():
            print(f"  {n:5} {s}")
        sys.exit(1 if found else 0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
