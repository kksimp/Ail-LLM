#!/usr/bin/env python3
# Prefix files (--save-cache, --load-cache) against fresh runs, on any model, recurrent and
# hybrid families included (their states go into format-2 files, src/llm/kvstate.ail).
#
#   ./run.sh prefixcheck MODEL [MODEL...] [--kv f64|f16|i8] [--long] [--act8]
#
# For each model: a prompt of about 300 tokens (--long: about 700, past RWKV's checkpoint
# every 256 positions and many of the gated delta net's copies), its first K ids saved to a
# file; then, each against a fresh run of the same ids (logits after the prompt compared
# byte for byte, and 24 greedy tokens):
#   1. the whole prompt from the file (feeds only what follows the file's ids),
#   2. the file's ids exactly (the last one fed again: the cache goes back one position),
#   3. a prompt that leaves the file's ids 37 positions before its end (an edit: the cache
#      goes back to the nearest state it kept), and one 9 positions before its end (inside
#      the last SSM_RUN_GAP positions of a long run, which keep no marks), and one at a
#      third of the file (with --long, before the gated delta nets' kept history: it
#      feeds again from the start),
#   4. the whole prompt from the file, one token at a time (--stepwise), and the prompt
#      with lookup drafts off (--no-lookup: a pass of drafts gives the same tokens),
#   5. a `serve` request primed from the file (`--prefix`), then a request that shares
#      part of it (the engine's reuse), each against a fresh `--ids` run.
# --act8: every run with --act 8 (the f32 recurrent states, stepped in place).
# --float-experts VOCAB.gguf: also tiny DeepSeek mixtures (tools/tiny_gguf.py, GGUF_PY) with F32,
#   F16 and BF16 experts, with --act 8: the batched experts (`moe_tokens`) take the one-token
#   path's single-precision products (`half32`), so --stepwise gives the same bits.
# Without MODEL: the tiny samebits model (attention only, format 1).
import json, os, subprocess, sys, tempfile

# The exact mode where a run names none (src/llm/auto.ail).
os.environ.setdefault("AIL_LLM_AUTO", "0")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def run(exe, args, logits=None):
    p = subprocess.run([exe] + args + (["--logits", logits] if logits else []),
                       capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit("prefixcheck: ail-llm failed: %s\n%s" % (" ".join(args), p.stderr))
    lines = p.stderr.splitlines()
    got = [l for l in lines if l.startswith("ids ")]
    pre = [l for l in lines if l.startswith("prompt ids ")]
    return {
        "ids": got[-1].split()[1:] if got else [],
        "prompt": pre[-1].split()[2:] if pre else [],
        "logits": open(logits, "rb").read() if logits else None,
        "err": lines,
    }


def serve_pair(exe, model, kv, kvf, a, b):
    """`serve` over standard input, primed from `kvf`, asked for `a` then `b` (lists of
    ids), greedy; returns the two answers."""
    reqs = "".join(json.dumps({"id": i, "ids": [int(x) for x in ids], "max_tokens": 24}) + "\n"
                   for i, ids in enumerate((a, b)))
    p = subprocess.run([exe, "serve", model, "--prefix", kvf] + kv, input=reqs, capture_output=True, text=True)
    out = [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")]
    out = [o for o in out if o.get("done") or o.get("error")]
    if p.returncode != 0 or len(out) != 2 or any("error" in o for o in out):
        sys.exit("prefixcheck: serve failed:\n%s\n%s" % (p.stdout, p.stderr))
    return out


def check(exe, model, kv, long_prompt, work, act8=False):
    # The text cut first: the whole file is about 3,000 tokens, which a large model's
    # tokenizing run would hold in memory for nothing.
    text = open(os.path.join(HERE, "trace-prompt.txt")).read()[:4000 if long_prompt else 1800]
    base = ([model, "--kv", kv] if kv else [model]) + (["--act", "8"] if act8 else [])
    prompt = run(exe, [model, text, "-n", "1", "--quiet"])["prompt"][:700 if long_prompt else 300]
    n = len(prompt)
    k = n * 2 // 3
    kvf = os.path.join(work, "prefix.kv")
    ok = True
    rows = []

    def ids_run(ids, extra=(), tag="x"):
        return run(exe, base[:1] + ["x", "--ids", " ".join(ids), "-n", "24", "--quiet"] + base[1:] + list(extra),
                   os.path.join(work, tag + ".logits"))

    def same(label, a, b, note=""):
        nonlocal ok
        good = a["logits"] == b["logits"] and a["ids"] == b["ids"]
        ok = ok and good
        rows.append("    %-34s %s%s" % (label, "same" if good else "DIFFERENT", note))

    run(exe, base[:1] + ["x", "--ids", " ".join(prompt[:k]), "-n", "1", "--quiet", "--save-cache", kvf] + base[1:])
    size = os.path.getsize(kvf)
    head = open(kvf, "rb").read(8)
    fresh = ids_run(prompt, tag="fresh")
    same("whole prompt from the file", ids_run(prompt, ["--load-cache", kvf], "a"), fresh)
    same("the file's ids exactly", ids_run(prompt[:k], ["--load-cache", kvf], "b"), ids_run(prompt[:k], tag="bf"))
    edit = prompt[:k - 37] + prompt[k + 5:k + 40]
    same("an edit 37 positions back", ids_run(edit, ["--load-cache", kvf], "c"), ids_run(edit, tag="cf"))
    near = prompt[:k - 9] + prompt[k + 5:k + 40]
    same("an edit 9 positions back", ids_run(near, ["--load-cache", kvf], "g"), ids_run(near, tag="gf"))
    deep = prompt[:k // 3] + prompt[k + 5:k + 40]
    same("an edit at a third of the file", ids_run(deep, ["--load-cache", kvf], "h"), ids_run(deep, tag="hf"))
    same("whole prompt from the file, --stepwise", ids_run(prompt, ["--load-cache", kvf, "--stepwise"], "d"), fresh)
    # Drafts never change the output: a pass of several decoded tokens keeps each one's state.
    same("lookup drafts off", ids_run(prompt, ["--no-lookup"], "n"), fresh)
    if os.environ.get("PREFIXCHECK_SERVE", "1") != "0":
        part = prompt[:k + 20] + prompt[5:40]
        sv = serve_pair(exe, model, base[1:], kvf, prompt, part)
        want_a, want_b = fresh["ids"], ids_run(part, tag="ef")["ids"]
        got_a = [str(x) for x in sv[0].get("ids", [])]
        got_b = [str(x) for x in sv[1].get("ids", [])]
        for label, g, w, r in (("serve --prefix: whole prompt", got_a, want_a, sv[0]),
                               ("serve: a request sharing part", got_b, want_b, sv[1])):
            good = g == w
            ok = ok and good
            rows.append("    %-34s %s (reused %s)" % (label, "same" if good else "DIFFERENT %s vs %s" % (g, w),
                                                      r.get("reused_tokens", "?")))
    print("%s: %d-token prompt, file of %d ids, format %s, %.1f MB" % (
        os.path.basename(model), n, k, head[:6].decode(errors="replace"), size / 1e6))
    print("\n".join(rows))
    return ok


def main():
    exe = sys.argv[1]
    args = sys.argv[2:]
    kv, long_prompt, act8, models, floats = None, False, False, [], []
    i = 0
    while i < len(args):
        if args[i] == "--kv":
            kv = args[i + 1]
            i += 2
            continue
        if args[i] == "--long":
            long_prompt = True
        elif args[i] == "--act8":
            act8 = True
        elif args[i] == "--float-experts":
            floats.append(args[i + 1])
            i += 2
            continue
        else:
            models.append(args[i])
        i += 1
    float_models = []
    for vocab in floats:
        d = tempfile.mkdtemp()
        for t in ("F32", "F16", "BF16"):
            out = os.path.join(d, "tiny-ds-%s.gguf" % t)
            extra = [] if t == "F32" else ["--experts", t]
            subprocess.run([sys.executable, os.path.join(HERE, "tiny_gguf.py"), "deepseek", out, vocab] + extra,
                           check=True, capture_output=True)
            float_models.append(out)
    if not models and float_models:
        models = float_models
        act8 = True
    elif float_models:
        models += float_models
    if not models:
        g = {"__file__": os.path.join(HERE, "samebits.py")}
        exec(open(os.path.join(HERE, "samebits.py")).read().replace("\nmain()\n", "\n"), g)
        models = [os.path.join(ROOT, "build", "samebits", "model")]
        g["tiny_model"](models[0])
    ok = True
    for m in models:
        ok = check(exe, m, kv, long_prompt, tempfile.mkdtemp(), act8) and ok
    print("prefixcheck: " + ("all same" if ok else "FAILED")
          + " (this binary against itself; compare --logits with main's build for a change)")
    sys.exit(0 if ok else 1)


main()
