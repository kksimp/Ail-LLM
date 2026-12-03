#!/usr/bin/env python3
# The 8-bit KV cache (--kv i8) against the half-precision one (--kv f16).
#
#   ./run.sh kvcheck [MODEL_DIR] [-n N] [--long 4096,16384]
#
# 1. Exactness (any model; without MODEL_DIR the tiny samebits model): in --kv i8 a prompt
#    fed in blocks and one token at a time gives the same logits and tokens, a prefix file
#    saved and loaded gives the same again, a half-wrong draft gives plain decoding's
#    tokens, and an i8 prefix file is refused by an f16 run with a clear error.
# 2. Quality: the check prompts (tools/check-prompts.txt) and, with a real model, the
#    modecheck prompts (--chat), decoded with f16 and i8: whether the tokens are
#    identical, the first differing position, and the KL divergence of the next-token
#    distributions after the prompt.
# 3. --long N,...: a prompt of about N tokens (this repository's sources), f16 against i8:
#    tokens, the cache's bytes as the program reports them, peak memory of the process,
#    prompt and decode speed.
import math, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def load_tool(name, *names):
    """Globals of another tool in tools/ without running its main()."""
    g = {"__file__": os.path.join(HERE, name)}
    exec(open(os.path.join(HERE, name)).read().replace("\nmain()\n", "\n"), g)
    return [g[n] for n in names]


def run(exe, args, logits=None):
    """Runs ail-llm; returns (returncode, stderr lines, logits list or None, peak RSS bytes)."""
    work = tempfile.mkdtemp()
    out, err = open(os.path.join(work, "out"), "w"), open(os.path.join(work, "err"), "w")
    extra = ["--logits", logits] if logits else []
    p = subprocess.Popen([exe] + args + extra, stdout=out, stderr=err)
    _, status, ru = os.wait4(p.pid, 0)
    p.returncode = os.waitstatus_to_exitcode(status)
    out.close()
    err.close()
    lines = open(os.path.join(work, "err")).read().splitlines()
    rss = ru.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    lg = [float(x) for x in open(logits).read().split()] if logits and p.returncode == 0 else None
    return p.returncode, lines, lg, rss


def ids_of(lines):
    got = [l for l in lines if l.startswith("ids ")]
    return got[-1].split()[1:] if got else None


def must(exe, args, logits=None):
    code, lines, lg, rss = run(exe, args, logits)
    if code != 0:
        sys.exit("kvcheck: ail-llm failed:\n" + "\n".join(lines))
    return lines, lg, rss


def softmax(x):
    m = max(x)
    e = [math.exp(v - m) for v in x]
    s = sum(e)
    return [v / s for v in e]


def first_diff(a, b):
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]:
        k += 1
    return k


def stat(lines):
    s = [l for l in lines if "tok/s" in l and l.startswith("load ")][-1]
    toks = s.split("prompt ")[1].split(" tok")[0]
    pre = float(s.split("ms (")[1].split(" tok/s")[0])
    dec = float(s.split("ms (")[2].split(" tok/s")[0])
    kv = [l for l in lines if l.startswith("kv cache: ")]
    kvb = int(kv[-1].split(" positions, ")[1].split(" bytes")[0]) if kv else 0
    return toks, pre, dec, kvb


def exactness(exe, model, vocab, work):
    ids = " ".join(str((7919 * i + 13) % (vocab - 8)) for i in range(150))
    first = " ".join(ids.split()[:100])
    kv8 = os.path.join(work, "prefix8.kv")
    base = [model, "x", "--ids", ids, "-n", "24", "--quiet", "--kv", "i8"]
    ok = True

    def same(label, a, b):
        nonlocal ok
        good = a == b
        ok = ok and good
        print("  %-44s %s" % (label, "same" if good else "DIFFERENT"))

    blk, lb, _ = must(exe, base, os.path.join(work, "b.logits"))
    stp, ls, _ = must(exe, base + ["--stepwise"], os.path.join(work, "s.logits"))
    same("block against one token at a time: logits", lb, ls)
    same("block against one token at a time: tokens", ids_of(blk), ids_of(stp))
    must(exe, [model, "x", "--ids", first, "-n", "1", "--quiet", "--kv", "i8", "--save-cache", kv8])
    pre, lp, _ = must(exe, base + ["--load-cache", kv8], os.path.join(work, "p.logits"))
    same("from an i8 prefix file: logits", lb, lp)
    same("from an i8 prefix file: tokens", ids_of(blk), ids_of(pre))
    plain = ids_of(must(exe, base[:5] + ["80", "--quiet", "--kv", "i8", "--no-lookup"])[0])
    half = list(plain)
    half[40] = str((int(half[40]) + 1) % (vocab - 8))
    drafted = ids_of(must(exe, base[:5] + ["80", "--quiet", "--kv", "i8", "--no-lookup", "--draft", " ".join(half)])[0])
    same("half-wrong draft against plain decoding", plain, drafted)
    code, lines, _, _ = run(exe, [model, "x", "--ids", ids, "-n", "4", "--quiet", "--kv", "f16", "--load-cache", kv8])
    refused = code != 0 and any("--kv i8" in l for l in lines)
    ok = ok and refused
    print("  %-44s %s" % ("i8 prefix file in an f16 run", "refused" if refused else "NOT REFUSED"))
    if refused:
        print("    " + [l for l in lines if "--kv i8" in l][-1])
    return ok


def quality(exe, model, n, prompts, chat):
    same = tot = agree = 0
    for i, prompt in enumerate(prompts):
        flags = ["--chat"] if chat else []
        a, la, _ = must(exe, [model, prompt, "-n", str(n), "--quiet", "--kv", "f16"] + flags,
                        os.path.join(tempfile.mkdtemp(), "a"))
        b, lb, _ = must(exe, [model, prompt, "-n", str(n), "--quiet", "--kv", "i8"] + flags,
                        os.path.join(tempfile.mkdtemp(), "b"))
        ia, ib = ids_of(a), ids_of(b)
        k = first_diff(ia, ib)
        pa, pb = softmax(la), softmax(lb)
        kl = sum(p * math.log((p + 1e-30) / (q + 1e-30)) for p, q in zip(pa, pb))
        diff = max(abs(x - y) for x, y in zip(la, lb))
        same += ia == ib
        tot += len(ia)
        agree += k
        where = "identical" if ia == ib else "first difference at output token %d" % k
        print("  prompt %2d: %3d tokens, %s | logits max diff %.4f, KL %.6f" % (i + 1, len(ia), where, diff, kl))
    print("  %d of %d outputs identical; %d of %d tokens before the first difference" % (same, len(prompts), agree, tot))


def long_text(n_chars):
    parts = []
    for d, _, files in sorted(os.walk(ROOT)):
        if any(x in d for x in ("/.git", "/build", "/.ail-src", "/.venv")):
            continue
        for f in sorted(files):
            if f.endswith((".ail", ".md", ".py")):
                parts.append(open(os.path.join(d, f), errors="replace").read())
    text = "\n".join(parts)
    while len(text) < n_chars:
        text += "\n" + text
    return text[:n_chars]


def long_runs(exe, model, sizes, n, work):
    path = os.path.join(work, "long.txt")
    open(path, "w").write(long_text(400000))
    ids = subprocess.run([exe, "tokenize", model, path], capture_output=True, text=True).stdout.split()
    per = 400000 / max(1, len(ids))
    for size in sizes:
        open(path, "w").write(long_text(int(size * per)))
        row = {}
        for kv in ("f16", "i8"):
            lines, _, rss = must(exe, [model, "--prompt-file", path, "-n", str(n), "--quiet", "--kv", kv])
            row[kv] = (ids_of(lines),) + stat(lines) + (rss,)
        a, b = row["f16"], row["i8"]
        k = first_diff(a[0], b[0])
        print("  about %d tokens (prompt %s): tokens %s" % (size, a[1], "identical" if a[0] == b[0] else "differ from output token %d" % k))
        for kv in ("f16", "i8"):
            r = row[kv]
            print("    %-4s cache %7.1f MB | peak RSS %7.1f MB | prompt %.2f tok/s | decode %.2f tok/s"
                  % (kv, r[4] / 1e6, r[5] / 1e6, r[2], r[3]))


def main():
    args = sys.argv[1:]
    if not args:
        sys.exit("usage: tools/kvcheck.py EXE [MODEL_DIR] [-n N] [--long 4096,16384]")
    exe = args.pop(0)
    n, sizes, model = 48, [], None
    while args:
        a = args.pop(0)
        if a == "-n":
            n = int(args.pop(0))
        elif a == "--long":
            sizes = [int(x) for x in args.pop(0).split(",") if x]
        else:
            model = a
    work = os.path.join(ROOT, "build", "kvcheck")
    os.makedirs(work, exist_ok=True)
    builtin = model is None
    if builtin:
        tiny_model, = load_tool("samebits.py", "tiny_model")
        model = os.path.join(work, "model")
        vocab = tiny_model(model)
    else:
        import json
        vocab = json.load(open(os.path.join(model, "config.json")))["vocab_size"]
    print("exactness of --kv i8:")
    ok = exactness(exe, model, vocab, work)
    print("quality, --kv i8 against --kv f16:")
    checks = [l for l in open(os.path.join(HERE, "check-prompts.txt")).read().splitlines() if l.strip()]
    quality(exe, model, n, checks, False)
    if not builtin:
        prompts, = load_tool("modecheck.py", "PROMPTS")
        quality(exe, model, n, prompts, True)
    if sizes:
        if builtin:
            print("--long needs a MODEL_DIR")
        else:
            print("long prompts:")
            long_runs(exe, model, sizes, n, work)
    print("exactness: " + ("all same" if ok else "FAILED"))
    sys.exit(0 if ok else 1)


main()
