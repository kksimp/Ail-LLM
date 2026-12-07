#!/usr/bin/env python3
"""`ail-llm embed` against llama.cpp's llama-embedding on a GGUF embedding model.

    tools/embedcheck.py MODEL.gguf [TEXT]...

For each text (three defaults): the token ids must equal llama-tokenize's,
and each vector (one, or one a token when the file pools nothing) must have a
cosine similarity of at least 0.9999 with llama-embedding's (both normalized
as llama-embedding does). LLAMA_EMBEDDING and LLAMA_TOKENIZE name llama.cpp's
programs. LLAMA_MODEL gives llama.cpp another file (say, a quantized file's
weights as F32, from `llama-quantize --allow-requantize IN OUT F32`, to test
`--exact` in EMBED_FLAGS without the rounding of its activations).
llama-embedding runs with flash attention off (LLAMA_FA=on turns
it on): its CPU flash attention sums the values in half precision, which
alone moves a vector by more than the bar. Prints a line a text and "all match" at the end, with the time each
took (wall clock, model load included).
"""
import math
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "ail-llm")
TEXTS = [
    "Hello world, this is a test.",
    "The quick brown fox jumps over the lazy dog near the riverbank at dawn.",
    "Embeddings map sentences to vectors; similar meanings land close together (e.g. cats & kittens).",
]
MIN_COS = 0.9999


def run(cmd):
    t = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    return p, time.time() - t


def number(x):
    try:
        float(x)
        return True
    except ValueError:
        return False


def vectors(text):
    return [[float(x) for x in line.split()] for line in text.splitlines() if line.split() and all(number(x) for x in line.split())]


def eos_suffix(model):
    """llama-tokenize adds the special tokens only when the file adds BOS; a
    file that adds EOS alone (T5) gets it from llama-embedding and from us."""
    sys.path.insert(0, os.path.join(ROOT, "tools", "ref"))
    from gguf_ref import read_gguf
    m = read_gguf(model)[1]
    if m.get("tokenizer.ggml.add_eos_token") and not m.get("tokenizer.ggml.add_bos_token", True):
        return " %d" % m["tokenizer.ggml.eos_token_id"]
    return ""


def llama_vectors(cmd):
    """llama-embedding's vectors: it prints them through its log thread, which
    can lose or cut them at exit, so it runs until two runs print the same."""
    seen = []
    for _ in range(6):
        p, sec = run(cmd)
        v = vectors(p.stdout)
        if v and v in seen:
            return v, p, sec
        if v:
            seen.append(v)
    return [], p, sec


def cos(a, b):
    num = sum(x * y for x, y in zip(a, b))
    da = math.sqrt(sum(x * x for x in a))
    db = math.sqrt(sum(y * y for y in b))
    return num / (da * db) if da and db else (1.0 if da == db else 0.0)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    model = sys.argv[1]
    texts = sys.argv[2:] or TEXTS
    le = os.environ.get("LLAMA_EMBEDDING")
    lt = os.environ.get("LLAMA_TOKENIZE")
    if not le or not lt:
        sys.exit("set LLAMA_EMBEDDING and LLAMA_TOKENIZE to llama.cpp's programs")
    fails = 0
    eos = eos_suffix(model)
    os.makedirs(os.path.join(ROOT, "build"), exist_ok=True)
    tf = os.path.join(ROOT, "build", "embedcheck-text.txt")
    for text in texts:
        with open(tf, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        got_ids = subprocess.run([BIN, "tokenize", model, tf], capture_output=True, text=True).stdout.strip()
        p = subprocess.run([lt, "-m", model, "-f", tf, "--ids", "--log-disable"], capture_output=True, text=True)
        want_ids = " ".join(p.stdout.replace("[", " ").replace("]", " ").replace(",", " ").split()) + eos
        if want_ids != got_ids:
            print(f"FAIL tokenize: {text}\n  want {want_ids}\n  got  {got_ids}")
            fails += 1
            continue
        want, lp, lsec = llama_vectors([le, "-m", os.environ.get("LLAMA_MODEL", model), "-p", text, "--embd-output-format", "raw", "-t", os.environ.get("THREADS", "4"), "-fa", os.environ.get("LLAMA_FA", "off")])
        ap, asec = run([BIN, "embed", model, text, "--raw"] + os.environ.get("EMBED_FLAGS", "").split())
        got = vectors(ap.stdout)
        if not want or len(want) != len(got):
            print(f"FAIL {text}: {len(want)} vectors from llama.cpp, {len(got)} from ail-llm\n{lp.stderr[-400:]}{ap.stderr[-400:]}")
            fails += 1
            continue
        c = min(cos(a, b) for a, b in zip(want, got))
        ok = c >= MIN_COS
        fails += 0 if ok else 1
        print(f"{'ok  ' if ok else 'FAIL'} cos {c:.7f} | {len(got)} vector(s) of {len(got[0])} | ail-llm {asec:.2f} s, llama.cpp {lsec:.2f} s | {text}")
    if fails:
        print(f"{fails} failed")
        sys.exit(1)
    print("all match")


main()
