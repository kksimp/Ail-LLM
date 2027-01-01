#!/usr/bin/env python3
# The 8-bit KV cache (--kv i8) against the half-precision one (--kv f16), for each form of
# its keys (AIL_LLM_KV8: q8_0, the default for heads of a multiple of 32, then kf16, the
# default for other heads, g16, head, g32, g8, chan).
#
#   ./run.sh kvcheck [MODEL_DIR|FILE.gguf] [-n N] [--variants q8_0,kf16,...] [--long 4096,16384]
#
# 1. Exactness (any model; without a model the tiny samebits model), for each form: a
#    prompt fed in blocks and one token at a time gives the same logits and tokens, a
#    prefix file saved and loaded gives the same again, a half-wrong draft gives plain
#    decoding's tokens, an f16 run refuses the i8 prefix file, and a run of another form
#    refuses it too.
# 2. Quality: the check prompts (tools/check-prompts.txt) and, with a real model, the
#    modecheck prompts (--chat), decoded with f16 once and with each form: per prompt
#    whether the tokens are identical, the first differing position and the KL divergence
#    after the prompt; then one summary line a form.
# 3. --long N,...: a prompt of about N tokens (this repository's sources), f16 and each
#    form: tokens, the cache's bytes as the program reports them, peak memory of the
#    process, prompt and decode speed.
import json, math, os, subprocess, sys, tempfile

# The exact mode where a run names none (src/llm/auto.ail).
os.environ.setdefault("AIL_LLM_AUTO", "0")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FORMS = ["q8_0", "kf16", "g16", "head", "g32", "g8", "chan"]


def load_tool(name, *names):
    """Globals of another tool in tools/ without running its main()."""
    g = {"__file__": os.path.join(HERE, name)}
    exec(open(os.path.join(HERE, name)).read().replace("\nmain()\n", "\n"), g)
    return [g[n] for n in names]


def kv(form):
    """The flags of a cache: "f16", or a form of the 8-bit cache."""
    return ["--kv", "f16"] if form == "f16" else ["--kv", "i8"]


def run(exe, args, form=None, logits=None):
    """Runs ail-llm (with AIL_LLM_KV8=form); returns (returncode, stderr lines, logits or
    None, peak RSS bytes)."""
    work = tempfile.mkdtemp()
    out, err = open(os.path.join(work, "out"), "w"), open(os.path.join(work, "err"), "w")
    env = dict(os.environ)
    env.pop("AIL_LLM_KV8", None)
    if form and form != "f16":
        env["AIL_LLM_KV8"] = form
    extra = (kv(form) if form else []) + (["--logits", logits] if logits else [])
    p = subprocess.Popen([exe] + args + extra, stdout=out, stderr=err, env=env)
    if hasattr(os, "wait4"):
        _, status, ru = os.wait4(p.pid, 0)
        p.returncode = os.waitstatus_to_exitcode(status)
        rss = ru.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    else:
        p.wait()  # Windows: no peak memory
        rss = 0
    out.close()
    err.close()
    lines = open(os.path.join(work, "err")).read().splitlines()
    lg = [float(x) for x in open(logits).read().split()] if logits and p.returncode == 0 else None
    return p.returncode, lines, lg, rss


def must(exe, args, form=None, logits=None):
    code, lines, lg, rss = run(exe, args, form, logits)
    if code != 0:
        sys.exit("kvcheck: ail-llm failed (%s):\n%s" % (form, "\n".join(lines)))
    return lines, lg, rss


def ids_of(lines):
    got = [l for l in lines if l.startswith("ids ")]
    return got[-1].split()[1:] if got else None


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
    kvl = [l for l in lines if l.startswith("kv cache: ")]
    kvb = int(kvl[-1].split(" positions, ")[1].split(" bytes")[0]) if kvl else 0
    return toks, pre, dec, kvb


def vocab_of(exe, model, work):
    """The vocabulary: config.json's, else (a .gguf file) the length of one run's logits."""
    cfg = os.path.join(model, "config.json")
    if os.path.isfile(cfg):
        return json.load(open(cfg))["vocab_size"]
    return len(must(exe, [model, "x", "-n", "1", "--quiet"], "f16", os.path.join(work, "v.logits"))[1])


def exactness(exe, model, vocab, work, form, other):
    ids = " ".join(str((7919 * i + 13) % (vocab - 8)) for i in range(150))
    first = " ".join(ids.split()[:100])
    kvf = os.path.join(work, "prefix-%s.kv" % form)
    base = [model, "x", "--ids", ids, "-n", "24", "--quiet"]
    ok = True

    def same(label, a, b):
        nonlocal ok
        good = a == b
        ok = ok and good
        if not good:
            print("    %s: %s DIFFERENT" % (form, label))

    blk, lb, _ = must(exe, base, form, os.path.join(work, "b.logits"))
    stp, ls, _ = must(exe, base + ["--stepwise"], form, os.path.join(work, "s.logits"))
    same("block against one token at a time: logits", lb, ls)
    same("block against one token at a time: tokens", ids_of(blk), ids_of(stp))
    must(exe, [model, "x", "--ids", first, "-n", "1", "--quiet", "--save-cache", kvf], form)
    pre, lp, _ = must(exe, base + ["--load-cache", kvf], form, os.path.join(work, "p.logits"))
    same("from a prefix file: logits", lb, lp)
    same("from a prefix file: tokens", ids_of(blk), ids_of(pre))
    gen = [model, "x", "--ids", ids, "-n", "80", "--quiet", "--no-lookup"]
    plain = ids_of(must(exe, gen, form)[0])
    half = list(plain)
    at = min(40, len(half) // 2)
    half[at] = str((int(half[at]) + 1) % (vocab - 8))
    drafted = ids_of(must(exe, gen + ["--draft", " ".join(half)], form)[0])
    same("half-wrong draft against plain decoding", plain, drafted)
    short = [model, "x", "--ids", ids, "-n", "4", "--quiet", "--load-cache", kvf]
    for by in ("f16", other):
        code, lines, _, _ = run(exe, short, by)
        refused = code != 0 and any("--kv i8" in l or "AIL_LLM_KV8" in l for l in lines)
        same("its prefix file refused by %s" % by, refused, True)
    print("  %-5s %s" % (form, "all same, its prefix file refused by f16 and %s" % other if ok else "FAILED"))
    return ok


def quality(exe, model, n, prompts, chat, forms):
    flags = ["--chat"] if chat else []
    base = []
    for prompt in prompts:
        lines, lg, _ = must(exe, [model, prompt, "-n", str(n), "--quiet"] + flags, "f16",
                            os.path.join(tempfile.mkdtemp(), "a"))
        base.append((ids_of(lines), lg))
    for form in forms:
        same = tot = agree = 0
        firsts, diffs, kls = [], [], []
        for i, prompt in enumerate(prompts):
            ia, la = base[i]
            lines, lb, _ = must(exe, [model, prompt, "-n", str(n), "--quiet"] + flags, form,
                                os.path.join(tempfile.mkdtemp(), "b"))
            ib = ids_of(lines)
            k = first_diff(ia, ib)
            pa, pb = softmax(la), softmax(lb)
            kls.append(sum(p * math.log((p + 1e-30) / (q + 1e-30)) for p, q in zip(pa, pb)))
            diffs.append(max(abs(x - y) for x, y in zip(la, lb)))
            same += ia == ib
            tot += len(ia)
            agree += k
            firsts.append("=" if ia == ib else str(k))
        print("  %-5s %2d of %d identical | %4d of %4d tokens before the first difference | first differences %s"
              " | logits max diff %.3f | KL mean %.5f max %.5f"
              % (form, same, len(prompts), agree, tot, " ".join(firsts), max(diffs),
                 sum(kls) / len(kls), max(kls)))


def long_text(n_chars):
    parts = []
    for d, _, files in sorted(os.walk(ROOT)):
        if any(x in d.replace(os.sep, "/") for x in ("/.git", "/build", "/.ail-src", "/.venv")):
            continue
        for f in sorted(files):
            if f.endswith((".ail", ".md", ".py")):
                parts.append(open(os.path.join(d, f), errors="replace").read())
    text = "\n".join(parts)
    while len(text) < n_chars:
        text += "\n" + text
    return text[:n_chars]


def long_runs(exe, model, sizes, n, work, forms):
    path = os.path.join(work, "long.txt")
    open(path, "w").write(long_text(400000))
    ids = subprocess.run([exe, "tokenize", model, path], capture_output=True, text=True).stdout.split()
    per = 400000 / max(1, len(ids))
    for size in sizes:
        open(path, "w").write(long_text(int(size * per)))
        rows = {}
        for form in ["f16"] + forms:
            lines, _, rss = must(exe, [model, "--prompt-file", path, "-n", str(n), "--quiet"], form)
            rows[form] = (ids_of(lines),) + stat(lines) + (rss,)
        print("  about %d tokens (prompt %s):" % (size, rows["f16"][1]))
        for form in ["f16"] + forms:
            r = rows[form]
            k = first_diff(rows["f16"][0], r[0])
            same = "identical" if r[0] == rows["f16"][0] else "differ from token %d" % k
            print("    %-5s cache %7.1f MB | peak RSS %7.1f MB | prompt %.2f tok/s | decode %.2f tok/s | %s"
                  % (form, r[4] / 1e6, r[5] / 1e6, r[2], r[3], same))


def main():
    args = sys.argv[1:]
    if not args:
        sys.exit("usage: tools/kvcheck.py EXE [MODEL_DIR|FILE.gguf] [-n N] [--variants LIST] [--long 4096,16384]")
    exe = args.pop(0)
    n, sizes, model, forms = 48, [], None, list(FORMS)
    while args:
        a = args.pop(0)
        if a == "-n":
            n = int(args.pop(0))
        elif a == "--long":
            sizes = [int(x) for x in args.pop(0).split(",") if x]
        elif a == "--variants":
            forms = [x for x in args.pop(0).split(",") if x]
            bad = [x for x in forms if x not in FORMS]
            if bad:
                sys.exit("kvcheck: unknown variants %s (known: %s)" % (",".join(bad), ",".join(FORMS)))
        else:
            model = a
    work = os.path.join(ROOT, "build", "kvcheck", os.path.basename(os.path.normpath(model or "tiny")))
    os.makedirs(work, exist_ok=True)
    builtin = model is None
    if builtin:
        tiny_model, = load_tool("samebits.py", "tiny_model")
        model = os.path.join(work, "model")
        vocab = tiny_model(model)
    else:
        vocab = vocab_of(exe, model, work)
    print("exactness of --kv i8, each form:")
    ok = True
    for i, form in enumerate(forms):
        other = FORMS[(FORMS.index(form) + 1) % len(FORMS)]
        ok = exactness(exe, model, vocab, work, form, other) and ok
    print("quality against --kv f16, the check prompts:")
    checks = [l for l in open(os.path.join(HERE, "check-prompts.txt")).read().splitlines() if l.strip()]
    quality(exe, model, n, checks, False, forms)
    if not builtin:
        prompts, = load_tool("modecheck.py", "PROMPTS")
        print("quality against --kv f16, the modecheck prompts (--chat):")
        quality(exe, model, n, prompts, True, forms)
    if sizes:
        if builtin:
            print("--long needs a MODEL_DIR")
        else:
            print("long prompts:")
            long_runs(exe, model, sizes, n, work, forms)
    print("exactness: " + ("all same" if ok else "FAILED"))
    sys.exit(0 if ok else 1)


main()
