#!/usr/bin/env python3
"""Every llama.cpp pre-tokenizer against llama.cpp itself, on one vocabulary.

    python3 tools/pre_sweep.py MODEL.gguf [--raw RAW.gguf] [--names a,b,...] [--texts FILE.json] [--work DIR] [--jobs N]

For each `tokenizer.ggml.pre` name llama.cpp knows (src/llm/pre_data.ail), this
writes a vocabulary-only copy of MODEL.gguf (its metadata, no tensors) with that
name, tokenizes every text of the texts file (tools/unicode/pre_texts.json, a
JSON list of strings) with llama.cpp's llama-tokenize ($LLAMA_TOKENIZE, --no-escape: the text as is) and with
ail-llm ($AIL_LLM, else build/ail-llm or build/ail-llm.exe), and compares the
ids. Prints one line a name and the first differing text; exits 1 on a mismatch.
Names whose pieces are raw UTF-8 (not byte-level) run on RAW.gguf's vocabulary (Gemma 4's,
llama.cpp's models/ggml-vocab-gemma-4.gguf), and are skipped without it. Needs no packages.
"""
import concurrent.futures
import json
import os
import re
import struct
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# GGUF value types and their fixed sizes.
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
STRING, ARRAY = 8, 9


def read_meta(path):
    """The header and the key/value pairs of a GGUF file, each as (key, raw bytes)."""
    with open(path, "rb") as f:
        head = f.read(24)
        if head[:4] != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file")
        version, _ntensors, nkv = struct.unpack("<IQQ", head[4:24])
        buf = f.read(64 << 20)
    at = 0

    def skip_value(t):
        nonlocal at
        if t == STRING:
            n = struct.unpack_from("<Q", buf, at)[0]
            at += 8 + n
        elif t == ARRAY:
            et, n = struct.unpack_from("<IQ", buf, at)
            at += 12
            if et == STRING:
                for _ in range(n):
                    m = struct.unpack_from("<Q", buf, at)[0]
                    at += 8 + m
            else:
                at += SIZES[et] * n
        else:
            at += SIZES[t]

    kvs = []
    for _ in range(nkv):
        start = at
        n = struct.unpack_from("<Q", buf, at)[0]
        key = buf[at + 8:at + 8 + n].decode("utf-8")
        at += 8 + n
        t = struct.unpack_from("<I", buf, at)[0]
        at += 4
        skip_value(t)
        kvs.append((key, buf[start:at]))
    return version, kvs


def gguf_string(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_vocab(path, version, kvs, pre):
    """A GGUF file with `kvs` (`tokenizer.ggml.pre` set to `pre`) and no tensors."""
    out = [kv for k, kv in kvs if k != "tokenizer.ggml.pre"]
    out.append(gguf_string("tokenizer.ggml.pre") + struct.pack("<I", STRING) + gguf_string(pre))
    body = b"".join(out)
    data = b"GGUF" + struct.pack("<IQQ", version, 0, len(out)) + body
    data += b"\0" * ((-len(data)) % 32)
    with open(path, "wb") as f:
        f.write(data)


def as_bpe(version, kvs):
    """`kvs` with the tokenizer model `gpt2`, so that `tokenizer.ggml.pre` counts."""
    model = gguf_string("tokenizer.ggml.model") + struct.pack("<I", STRING) + gguf_string("gpt2")
    return version, [kv for kv in kvs if kv[0] != "tokenizer.ggml.model"] + [("tokenizer.ggml.model", model)]


def pre_names():
    src = open(os.path.join(ROOT, "src/llm/pre_data.ail"), encoding="utf-8").read()
    raw = set(re.findall(r'"(\w+)"', src[src.index("PRE_RAW_TYPES"):src.index("PRE_NAMES")]))
    names = []
    for m in re.finditer(r'^    \("((?:[^"\\]|\\.)*)", "(\w+)", ', src[src.index("PRE_NAMES :="):], re.M):
        names.append((m.group(1), m.group(2) in raw))
    return names


def ail_bin():
    if os.environ.get("AIL_LLM"):
        return os.environ["AIL_LLM"]
    for b in ("build/ail-llm.exe", "build/ail-llm"):
        if os.path.exists(os.path.join(ROOT, b)):
            return os.path.join(ROOT, b)
    raise SystemExit("no build/ail-llm: build first (./run.sh build or .\\run.ps1 build)")


def ids_of(cmd):
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode != 0:
        return "error: " + p.stderr.decode("utf-8", "replace").strip().splitlines()[-1:][0] if p.stderr.strip() else f"error: exit {p.returncode}"
    out = p.stdout.decode("utf-8", "replace")
    return " ".join(re.findall(r"-?\d+", out.strip().splitlines()[-1] if out.strip() else ""))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    model = args[0]
    opt = {args[i]: args[i + 1] for i in range(1, len(args) - 1, 2)}
    llama = os.environ.get("LLAMA_TOKENIZE") or raise_(SystemExit("set LLAMA_TOKENIZE to llama.cpp's llama-tokenize"))
    texts = json.load(open(opt.get("--texts", os.path.join(ROOT, "tools/unicode/pre_texts.json")), encoding="utf-8"))
    work = opt.get("--work", os.path.join(ROOT, "build", "pre-sweep"))
    os.makedirs(work, exist_ok=True)
    tfiles = []
    for i, t in enumerate(texts):
        p = os.path.join(work, f"text{i:03}.txt")
        with open(p, "wb") as f:
            f.write(t.encode("utf-8"))
        tfiles.append(p)
    version, kvs = read_meta(model)
    raw_meta = as_bpe(*read_meta(opt["--raw"])) if "--raw" in opt else None
    names = pre_names()
    if "--names" in opt:
        want = opt["--names"].split(",")
        names = [n for n in names if n[0] in want]
    ail = ail_bin()

    def sweep(entry):
        name, raw = entry
        if raw and not raw_meta:
            return False, [f"skip  {name}: raw UTF-8 pieces (name a vocabulary with --raw)"]
        vocab = os.path.join(work, f"vocab-{re.sub(r'[^A-Za-z0-9_.-]', '_', name)}.gguf")
        write_vocab(vocab, *(raw_meta if raw else (version, kvs)), name)
        fails = []
        for i, tf in enumerate(tfiles):
            want = ids_of([llama, "-m", vocab, "-f", tf, "--ids", "--no-escape", "--log-disable"])
            got = ids_of([ail, "tokenize", vocab, tf])
            if want != got:
                fails.append((i, want, got))
        if not fails:
            return False, [f"ok    {name}: {len(tfiles)} texts"]
        i, want, got = fails[0]
        return True, [f"FAIL  {name}: {len(fails)} of {len(tfiles)} texts differ ({' '.join(str(f[0]) for f in fails)}); first text {i} {texts[i][:60]!r}",
                      f"      llama.cpp {want[:300]}",
                      f"      ail-llm   {got[:300]}"]

    # One name a worker: a name's texts run in turn, so ail-llm builds the
    # vocabulary's table cache once.
    jobs = int(opt.get("--jobs", str(max(1, (os.cpu_count() or 2) // 2))))
    bad = 0
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        for failed, lines in pool.map(sweep, names):
            bad += failed
            print("\n".join(lines), flush=True)
    print("all match" if bad == 0 else f"{bad} names differ")
    sys.exit(1 if bad else 0)


def raise_(e):
    raise e


main()
