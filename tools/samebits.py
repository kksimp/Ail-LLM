#!/usr/bin/env python3
# Same-bits test: do two machines compute the same numbers?
#
#   ./run.sh samebits              a tiny built-in model; compares with tools/samebits.expect
#   ./run.sh samebits MODEL_DIR    a real model: prints the hashes to compare between machines
#
# It feeds one fixed list of token ids through the block path and through the one-token
# path, writes the logits after the prompt (every digit, so equal text means equal bits),
# generates 24 greedy tokens, and prints a SHA-256 of each. The same hashes on x86-64 and
# ARM64, Linux and macOS, mean a KV cache or a score made on one machine is valid on another
# (docs/EDGE.md ideas 1 and 4). The tiny model needs no download and no NumPy: its weights
# are SHAKE-256 output. `--accel` builds use f32 on the GPU and are not expected to match.
import hashlib, json, os, struct, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPECT = os.path.join(ROOT, "tools", "samebits.expect")


def bf16(x):
    return struct.unpack("<I", struct.pack("<f", x))[0] >> 16


def tiny_model(out, salt=b""):
    """A 4-layer MLX 4-bit model, dim 256, from SHAKE-256: the same bytes everywhere
    (`salt`: other weights of the same shapes, a helper that guesses wrong)."""
    os.makedirs(out, exist_ok=True)
    dim, layers, heads, kv, ffn, vocab, group = 256, 4, 4, 2, 1024, 1024, 64
    hd = dim // heads
    tensors = []

    def lin(name, rows, cols, bias=False):
        seed = salt + name.encode()
        w = hashlib.shake_256(b"w" + seed).digest(rows * cols // 2)
        g = rows * cols // group
        pick = hashlib.shake_256(b"s" + seed).digest(g)
        sc, bi = bytearray(), bytearray()
        for i in range(g):
            s = 0.012 + 0.00002 * pick[i]
            s = struct.unpack("<f", struct.pack("<I", bf16(s) << 16))[0]
            sc += struct.pack("<H", bf16(s))
            bi += struct.pack("<H", bf16(-7.5 * s))
        tensors.append((name + ".weight", "U32", [rows, cols // 8], w))
        tensors.append((name + ".scales", "BF16", [rows, cols // group], bytes(sc)))
        tensors.append((name + ".biases", "BF16", [rows, cols // group], bytes(bi)))
        if bias:
            pb = hashlib.shake_256(b"b" + seed).digest(rows)
            tensors.append((name + ".bias", "BF16", [rows],
                            b"".join(struct.pack("<H", bf16((v - 127.5) / 4096.0)) for v in pb)))

    ones = struct.pack("<H", bf16(1.0)) * dim
    for i in range(layers):
        p = "model.layers.%d" % i
        lin(p + ".self_attn.q_proj", dim, dim, True)
        lin(p + ".self_attn.k_proj", kv * hd, dim, True)
        lin(p + ".self_attn.v_proj", kv * hd, dim, True)
        lin(p + ".self_attn.o_proj", dim, dim)
        lin(p + ".mlp.gate_proj", ffn, dim)
        lin(p + ".mlp.up_proj", ffn, dim)
        lin(p + ".mlp.down_proj", dim, ffn)
        tensors.append((p + ".input_layernorm.weight", "BF16", [dim], ones))
        tensors.append((p + ".post_attention_layernorm.weight", "BF16", [dim], ones))
    lin("model.embed_tokens", vocab, dim)
    tensors.append(("model.norm.weight", "BF16", [dim], ones))
    hdr, off = {}, 0
    for name, dt, shape, data in tensors:
        hdr[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(data)]}
        off += len(data)
    h = json.dumps(hdr, sort_keys=True).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(os.path.join(out, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for _, _, _, data in tensors:
            f.write(data)
    cfg = {"hidden_size": dim, "num_hidden_layers": layers, "num_attention_heads": heads,
           "num_key_value_heads": kv, "intermediate_size": ffn, "vocab_size": vocab,
           "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "eos_token_id": vocab + 1,
           "quantization": {"bits": 4, "group_size": group}}
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"))
    voc = {(chr(b) if 33 <= b < 127 and b not in (34, 92) else chr(0x100 + b)): b for b in range(256)}
    json.dump({"model": {"type": "BPE", "vocab": voc, "merges": []}, "added_tokens": []},
              open(os.path.join(out, "tokenizer.json"), "w"))
    return vocab


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    exe = sys.argv[1]
    # SAMEBITS_EXTRA: flags added to every generation, such as "--gpu-head exact", which must
    # leave every hash unchanged.
    more = os.environ.get("SAMEBITS_EXTRA", "").split()
    work = os.path.join(ROOT, "build", "samebits")
    os.makedirs(work, exist_ok=True)
    builtin = len(sys.argv) < 3
    if builtin:
        model = os.path.join(work, "model")
        vocab = tiny_model(model)
    else:
        model = sys.argv[2]
        vocab = json.load(open(os.path.join(model, "config.json")))["vocab_size"]
    # 150 ids: more than one prefill block (128), so both block sizes and the cache are covered.
    ids = " ".join(str((7919 * i + 13) % (vocab - 8)) for i in range(150))
    rows = []
    first = " ".join(ids.split()[:100])
    kv = os.path.join(work, "prefix.kv")
    kv16 = os.path.join(work, "prefix16.kv")
    runs = (
        # The exact cache (--kv f64).
        ("block", ids, ["--kv", "f64"]),
        ("stepwise", ids, ["--kv", "f64", "--stepwise"]),
        # A prefix cache of the first 100 ids goes to a file; the last run loads it.
        ("save", first, ["--kv", "f64", "--save-cache", kv]),
        ("prefix", ids, ["--kv", "f64", "--load-cache", kv]),
        # The default, half-precision cache (--kv f16): other numbers than the exact one, but
        # the same on every machine, on both paths and from its own prefix file.
        ("f16 block", ids, ["--kv", "f16"]),
        ("f16 stepwise", ids, ["--kv", "f16", "--stepwise"]),
        ("f16 save", first, ["--kv", "f16", "--save-cache", kv16]),
        ("f16 prefix", ids, ["--kv", "f16", "--load-cache", kv16]),
        # The opt-in 8-bit activation mode (--act 8): other numbers again, the same on every
        # machine and on both paths.
        ("act8 block", ids, ["--kv", "f64", "--act", "8"]),
        ("act8 stepwise", ids, ["--kv", "f64", "--act", "8", "--stepwise"]),
    )
    said_gpu = []
    for label, feed, extra in runs:
        lf = os.path.join(work, label.replace(" ", "-") + ".logits")
        p = subprocess.run([exe, model, "x", "--ids", feed, "-n", "24", "--quiet", "--logits", lf] + extra + more,
                           capture_output=True, text=True)
        if p.returncode != 0:
            sys.exit("samebits: ail-llm failed:\n" + p.stderr)
        # What SAMEBITS_EXTRA's GPU flags did, once: the device, or why they stayed on the CPU.
        for l in p.stderr.splitlines():
            if more and l.startswith(("--gpu-head", "--gpu-layers")) and l not in said_gpu:
                said_gpu.append(l)
                print(label + ": " + l)
        if label.endswith("save"):
            rows.append((label.replace("save", "prefix file"), sha(kv16 if "f16" in label else kv)))
            continue
        gen = [l for l in p.stderr.splitlines() if l.startswith("ids ")][-1]
        rows.append((label + " logits", sha(lf)))
        rows.append((label + " tokens", hashlib.sha256(gen.encode()).hexdigest()))
    # Drafts: the right tokens, tokens that go wrong half way, and sampling with a seed.
    # Each must give the tokens of the run without a draft.
    def gen(extra):
        p = subprocess.run([exe, model, "x", "--ids", ids, "-n", "80", "--quiet"] + extra + more,
                           capture_output=True, text=True)
        if p.returncode != 0:
            sys.exit("samebits: ail-llm failed:\n" + p.stderr)
        took = [l for l in p.stderr.splitlines() if l.startswith("drafts: ")]
        return [l for l in p.stderr.splitlines() if l.startswith("ids ")][-1][4:], took
    drafts = True
    for sampling in ([], ["--sample", "--seed", "7", "--temp", "0.8"]):
        plain, _ = gen(sampling + ["--no-lookup"])
        half = plain.split()
        half[40] = str((int(half[40]) + 1) % (vocab - 8))
        for d in (plain, " ".join(half)):
            got, took = gen(sampling + ["--no-lookup", "--draft", d])
            drafts = drafts and got == plain and len(took) == 1
        got, _ = gen(sampling)
        drafts = drafts and got == plain
    # A helper model (--helper, src/llm/helper.ail): the model itself (every draft right)
    # and other weights (mostly wrong), in turn and on its own task, greedy and sampled,
    # exact and 8-bit. Each must give the tokens of plain decoding.
    helped = True
    if builtin:
        other = os.path.join(work, "helper")
        tiny_model(other, b"helper")
        for act in ([], ["--act", "8"]):
            for sampling in ([], ["--sample", "--seed", "7", "--temp", "0.8"]):
                plain, _ = gen(act + sampling + ["--no-lookup"])
                for hm in (model, other):
                    for how in ([], ["--helper-threads", "1"], ["--helper-act", "exact"]):
                        got, _ = gen(act + sampling + ["--helper", hm, "--helper-p", "0", "--helper-force"] + how)
                        helped = helped and got == plain
    # Draft trees (AIL_LLM_DRAFT_TREE, src/llm/spec.ail): a branch beside the fed draft, all
    # in one pass. Reference ids hold the plain output twice: as it is, then (more recent, so
    # drafted first) with a token changed every 20, so that a pass's draft goes wrong where its
    # branch is right. Forced and by the policy, greedy and sampled, exact and 8-bit, both
    # caches: each must give the tokens of plain decoding, and the forced runs must feed trees.
    treed = True
    trees = [0, 0, 0]
    if builtin:
        for act in ([], ["--act", "8"]):
            for kv in ([], ["--kv", "f64"]):
                for sampling in ([], ["--sample", "--seed", "7", "--temp", "0.8"]):
                    flags = act + kv + sampling
                    def tree_gen(extra, mode):
                        env = dict(os.environ)
                        if mode:
                            env["AIL_LLM_DRAFT_TREE"] = mode
                        p = subprocess.run([exe, model, "x", "--ids", ids, "-n", "120", "--quiet"] + flags + extra
                                           + more, capture_output=True, text=True, env=env)
                        if p.returncode != 0:
                            sys.exit("samebits: ail-llm failed:\n" + p.stderr)
                        said = [l for l in p.stderr.splitlines() if l.startswith("draft tree: ")]
                        return [l for l in p.stderr.splitlines() if l.startswith("ids ")][-1][4:], said
                    plain, _ = tree_gen(["--no-lookup"], "")
                    right = plain.split()
                    wrong = list(right)
                    for j in range(20, len(wrong), 20):
                        wrong[j] = str((int(wrong[j]) + 1) % (vocab - 8))
                    rf = os.path.join(work, "tree-right.ids")
                    wf = os.path.join(work, "tree-wrong.ids")
                    open(rf, "w").write(" ".join(right) + "\n")
                    open(wf, "w").write(" ".join(wrong) + "\n")
                    for mode in ("force", "1"):
                        got, said = tree_gen(["--draft-ids-file", rf, "--draft-ids-file", wf], mode)
                        treed = treed and got == plain and len(said) == 1
                        # "draft tree: N tree passes, B of F branch tokens chosen"
                        w = said[0].split() if said else ["", "", "0", "", "", "0", "", "0"]
                        if mode == "force":
                            trees[0] += int(w[2])
                            trees[1] += int(w[5])
                            trees[2] += int(w[7])
        treed = treed and trees[0] > 0
        print("plain decoding and draft trees (forced: %d tree passes, %d of %d branch tokens chosen): %s"
              % (trees[0], trees[1], trees[2], "same tokens" if treed else "DIFFERENT"))
    # The memo file (memo.ail): written by a short run, then trusted (its tokens emitted,
    # the model fed behind them in blocks), then as a draft, then damaged half way.
    memo = os.path.join(work, "memo.bin")
    if os.path.exists(memo):
        os.remove(memo)
    plain, _ = gen([])
    short = subprocess.run([exe, model, "x", "--ids", ids, "-n", "40", "--quiet", "--memo", memo],
                           capture_output=True, text=True)
    memod = short.returncode == 0 and \
        [l for l in short.stderr.splitlines() if l.startswith("ids ")][-1][4:] == " ".join(plain.split()[:40])
    for extra in (["--memo", memo, "--memo-trust"], ["--memo", memo], ["--memo", memo, "--memo-trust"]):
        got, _ = gen(extra)
        memod = memod and got == plain
    d = bytearray(open(memo, "rb").read())
    d[48 + 16 * 20 + 13] ^= 1
    open(memo, "wb").write(bytes(d))
    for extra in (["--memo", memo], ["--memo", memo, "--memo-trust"]):
        got, _ = gen(extra)
        memod = memod and got == plain
    # The resident engine: requests that type through earlier output (answered from
    # the greedy memo), that leave it, and one with a half-right draft, each against
    # a fresh run.
    served = True
    if builtin:
        base = [int(t) for t in ids.split()]
        full = [int(t) for t in gen(["--no-lookup"])[0].split()]
        bad = full[:40] + [(full[40] + 1) % (vocab - 8)] + full[41:]
        reqs = [(base, 30, None), (base + full[:10], 8, None), (base + full[:12], 40, None),
                (base + full[:30], 30, None), (base + full[:5] + [3], 6, None),
                (base + full[:5], 20, None), (base, 60, bad)]
        lines = []
        for k, (i, n, d) in enumerate(reqs):
            r = {"id": k, "ids": i, "max_tokens": n}
            if d:
                r["draft_ids"] = d
            lines.append(json.dumps(r))
        wants = []
        for i, n, d in reqs:
            p = subprocess.run([exe, model, "x", "--ids", " ".join(map(str, i)), "-n", str(n), "--quiet", "--no-lookup"] + more,
                               capture_output=True, text=True)
            wants.append([l for l in p.stderr.splitlines() if l.startswith("ids ")][-1][4:])
        # Plain, then with a new memo file as a draft (written), then trusted.
        smemo = os.path.join(work, "serve-memo.bin")
        if os.path.exists(smemo):
            os.remove(smemo)
        for extra in ([], ["--memo", smemo], ["--memo-trust", smemo]):
            p = subprocess.run([exe, "serve", model] + extra, input="\n".join(lines) + "\n",
                               capture_output=True, text=True)
            done = [json.loads(l) for l in p.stdout.splitlines() if '"done"' in l]
            served = served and len(done) == len(reqs)
            for want, got in zip(wants, done):
                served = served and " ".join(map(str, got["ids"])) == want
        print("fresh runs and a resident engine (memo, drafts): " + ("same tokens" if served else "DIFFERENT"))
        # Paced over HTTP: the engine works ahead between requests (src/llm/ahead.ail),
        # and every session's answers have the ids of the same session with it off.
        sys.path.insert(0, os.path.join(ROOT, "tools"))
        import ahead
        try:
            paced = ahead.compare(exe, model, 12, 0.5, base, show=False) == 0
        except Exception as err:
            print("work ahead over HTTP: " + str(err))
            paced = False
        print("work ahead over HTTP, off and on (paced sessions): " + ("same tokens" if paced else "DIFFERENT"))
        served = served and paced
        # Concurrent requests over HTTP (shared passes, src/llm/engine.ail): each answer
        # has the ids of the same request alone, greedy and sampled, with drafts from
        # repeats and a caller's draft, prompts that share prefixes, a long prompt fed in
        # slices, and more requests than one pass takes; exact and 8-bit.
        import share
        creqs = []
        for s in range(7):
            r = {"prompt": base[:40 + 13 * s], "max_tokens": 24 + 4 * s}
            if s % 3 == 1:
                r.update({"temperature": 0.8, "seed": 11 + s})
            if s == 6:
                # A long prompt sharing nothing: fed in slices between the others' passes.
                r["prompt"] = base[::-1]
            if s == 0:
                # Drafted in the spare slots of the shared passes (checked below).
                r["draft_ids"] = full[:20]
                r["prompt"] = base
            creqs.append(r)
        try:
            srows = []
            together = share.compare(exe, model, [2, 7], creqs, more, show=False, rows=srows) == 0
            # Two streams in passes of 5 slots: the first one's draft rides in them
            # (more tokens fed than two a shared pass).
            together = together and srows[0][6] > 0 and srows[0][7] > 2 * srows[0][6]
            together = together and share.compare(exe, model, [7], creqs, more + ["--act", "8"], show=False) == 0
        except Exception as err:
            print("concurrent requests over HTTP: " + str(err))
            together = False
        print("requests alone and concurrent over HTTP (exact and 8-bit): " + ("same tokens" if together else "DIFFERENT"))
        served = served and together
    # Several streams in shared passes (`steps_multi`): each stream's tokens are those it
    # gets alone, at every width, more streams than one pass takes included; and a
    # stream alone gives the tokens of a plain run.
    plist = [" ".join(ids.split()[:40 + 13 * s]) for s in range(7)]
    pf = os.path.join(work, "batch.txt")
    open(pf, "w").write("\n".join(plist) + "\n")
    batched = True
    for extra in (["--widths", "1 2 5 7"], ["--act", "8", "--widths", "7"]):
        p = subprocess.run([exe, "batch", model, pf, "--ids", "-n", "30"] + extra, capture_output=True, text=True)
        lines = p.stderr.splitlines()
        tot = [l for l in lines if l.startswith("streams ")]
        batched = batched and p.returncode == 0 and len(tot) > 0 and all(
            l.endswith("%s of %s streams same ids" % (l.split()[1], l.split()[1])) for l in tot)
        for s in (0, 6):
            q = subprocess.run([exe, model, "x", "--ids", plist[s], "-n", "30", "--quiet", "--no-lookup"] + extra[:-2],
                               capture_output=True, text=True)
            want = [l for l in q.stderr.splitlines() if l.startswith("ids ")][-1][4:]
            got = [l for l in lines if l.startswith("ids %d " % s)]
            batched = batched and len(got) == 1 and got[0][len("ids %d " % s):] == want
    # The greedy head on the GPU (`--gpu-head greedy`, macOS): the CPU's tokens, in both
    # activation modes. Elsewhere the head stays on the CPU, and the line says so.
    gh = True
    where = ""
    for act in ([], ["--act", "8"]):
        cpu, _ = gen(act)
        p = subprocess.run([exe, model, "x", "--ids", ids, "-n", "80", "--quiet"] + act + more
                           + ["--gpu-head", "greedy"], capture_output=True, text=True)
        if p.returncode != 0:
            sys.exit("samebits: ail-llm failed:\n" + p.stderr)
        got = [l for l in p.stderr.splitlines() if l.startswith("ids ")][-1][4:]
        said = [l for l in p.stderr.splitlines() if l.startswith("--gpu-head")]
        where = where or (said[0] if said else "")
        gh = gh and got == cpu
    print("head on the CPU and greedy head on the GPU: " + ("same tokens" if gh else "DIFFERENT") + " (" + where + ")")
    ok_gh = gh
    # The f32 token (--gpu-token, src/llm/gtok.ail) is AIL's f32 profile, not the exact path's numbers: its greedy
    # ids are reported against the exact path's, not required to equal them. Where its kernels do not run (they
    # are Metal only), AIL_LLM_TOKEN_CPU=1 runs the profile's CPU reference in the device's place.
    exact = gen([])[0].split()
    for form in ("f32", "f32-fused", "f32-plain", "std", "std1"):
        env = dict(os.environ)
        for attempt in (0, 1):
            p = subprocess.run([exe, model, "x", "--ids", ids, "-n", "80", "--quiet"] + more + ["--gpu-token", form],
                               capture_output=True, text=True, env=env)
            if p.returncode != 0:
                sys.exit("samebits: ail-llm failed:\n" + p.stderr)
            said = ([l for l in p.stderr.splitlines() if l.startswith("--gpu-token")] or [""])[0]
            if "not run" in said and attempt == 0:
                env["AIL_LLM_TOKEN_CPU"] = "1"
                continue
            break
        got = [l for l in p.stderr.splitlines() if l.startswith("ids ")][-1][4:].split()
        k = 0
        while k < min(len(got), len(exact)) and got[k] == exact[k]:
            k += 1
        where = "the device" if "Metal" in said else ("the CPU reference" if "CPU reference" in said else "NOT RUN")
        tail = "all equal" if k == len(exact) == len(got) else "first difference at %d" % k
        # The ids' hash is the same on the device and on the CPU reference (the load check holds them to the same
        # bits), so it compares a Mac's device run with a Linux box's CPU reference run.
        idh = hashlib.sha256(" ".join(got).encode()).hexdigest()[:16]
        print("f32 token %s on %s: %d of %d greedy ids equal to the exact path's (%s; reported, not required); ids %s"
              % (form, where, k, len(exact), tail, idh))
        print("  " + said)
    text = "".join("%s %s\n" % (h, k) for k, h in rows)
    print(text, end="")
    ok = rows[0][1] == rows[2][1] and rows[1][1] == rows[3][1]
    print("block path and one-token path: " + ("same bits" if ok else "DIFFERENT"))
    pre = rows[0][1] == rows[5][1] and rows[1][1] == rows[6][1]
    print("fresh run and run from a prefix file: " + ("same bits" if pre else "DIFFERENT"))
    print("plain decoding and decoding with drafts: " + ("same tokens" if drafts else "DIFFERENT"))
    print("plain decoding and decoding with a helper model: " + ("same tokens" if helped else "DIFFERENT"))
    print("plain decoding and a memo file (written, trusted, drafted, damaged): " + ("same tokens" if memod else "DIFFERENT"))
    lo = rows[7][1] == rows[9][1] == rows[12][1] and rows[8][1] == rows[10][1] == rows[13][1]
    print("default half-precision cache, block, one-token and prefix file: " + ("same bits" if lo else "DIFFERENT"))
    a8 = rows[14][1] == rows[16][1] and rows[15][1] == rows[17][1]
    print("8-bit activation mode, block and one-token: " + ("same bits" if a8 else "DIFFERENT"))
    print("streams alone and in shared passes (exact and 8-bit): " + ("same tokens" if batched else "DIFFERENT"))
    ok = ok and pre and drafts and helped and treed and memod and served and lo and a8 and batched and ok_gh
    if builtin:
        if os.environ.get("SAMEBITS_WRITE") == "1":
            open(EXPECT, "w").write(text)
            print("wrote " + EXPECT)
        elif os.path.exists(EXPECT):
            same = open(EXPECT).read() == text
            print("this machine against tools/samebits.expect: " + ("same bits" if same else "DIFFERENT"))
            ok = ok and same
    else:
        print("compare these hashes with another machine's run on the same model files")
    sys.exit(0 if ok else 1)


main()
