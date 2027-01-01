#!/usr/bin/env python3
# tools/check.sh in Python, for Windows (.\run.ps1 check MODEL); the same prompts, rules and verdicts:
# the tokenizer's ids and the greedy tokens must equal the NumPy reference's (tools/ref/ref.py),
# with the exact cache (--kv f64) and, within F16_MARGIN, with the default half-precision cache.
# A .gguf file has no tokenizer.json: the reference takes ail-llm's ids; with LLAMA_TOKENIZE naming
# llama.cpp's llama-tokenize, the ids are checked against llama.cpp's.
# CHECK_EXTRA: flags added to every generation, such as "--gpu-layers exact" or "--gpu-moe exact"
# (the same tokens).
# Needs numpy, tokenizers and gguf (gguf-py, for the I-quant formats) (installed into .venv-ref if missing).
import os, subprocess, sys

# The exact mode where a run names none (src/llm/auto.ail).
os.environ.setdefault("AIL_LLM_AUTO", "0")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
WIN = os.name == "nt"
BIN = os.path.join("build", "ail-llm.exe" if WIN else "ail-llm")


def ref_python():
    try:
        import numpy, tokenizers, gguf  # noqa: F401
        return sys.executable
    except ImportError:
        pass
    venv = ".venv-ref"
    py = os.path.join(venv, "Scripts", "python.exe") if WIN else os.path.join(venv, "bin", "python")
    if not os.path.exists(py):
        subprocess.check_call([sys.executable, "-m", "venv", venv])
    subprocess.check_call([py, "-m", "pip", "-q", "install", "numpy", "tokenizers", "gguf"])
    return py


def out(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8").stdout


def ail_ids(model, extra):
    # ail-llm prints its ids line on stderr with --quiet, as run.sh's `2>&1 | sed` reads it.
    p = subprocess.run([BIN, model, "--ids", got_ids_cache, "-n", str(N), "--quiet"] + extra + os.environ.get("CHECK_EXTRA", "").split(),
                       capture_output=True, text=True, encoding="utf-8")
    for line in (p.stdout + p.stderr).splitlines():
        if line.startswith("ids "):
            return line[4:].strip()
    return ""


def near(want, got, ref, margin, rel=0.0):
    # Tolerated where the reference's top two are closer than the margin, or than `rel`
    # times the top logit (F16_REL: models with large logits, as Pythia's near 16).
    toks = [l.split() for l in ref.splitlines() if l.startswith("tok ")]
    for j, (w, g) in enumerate(zip(want.split(), got.split())):
        if w != g:
            m, top = float(toks[j][-1]), abs(float(toks[j][3]))
            return f"diverges at token {j}, reference margin {m}" if m < max(margin, rel * top) else None
    return None


N = 8
got_ids_cache = ""


def main():
    global got_ids_cache
    if len(sys.argv) < 2:
        sys.exit("usage: tools/check.py MODEL_DIR|FILE.gguf")
    model = sys.argv[1]
    gguf = model.endswith(".gguf")
    margin16 = float(os.environ.get("F16_MARGIN", "0.05"))
    rel16 = float(os.environ.get("F16_REL", "0.01"))
    py = ref_python()
    os.makedirs("build", exist_ok=True)
    fails = nears = 0
    for prompt in open("tools/check-prompts.txt", encoding="utf-8").read().splitlines():
        if not prompt:
            continue
        with open("build/check-prompt.txt", "w", encoding="utf-8", newline="") as f:
            f.write(prompt)
        got_ids = out([BIN, "tokenize", model, "build/check-prompt.txt"]).strip()
        got_ids_cache = got_ids
        if gguf and os.environ.get("LLAMA_TOKENIZE"):
            # llama.cpp's own ids for the prompt (BOS included as it adds it).
            lt = out([os.environ["LLAMA_TOKENIZE"], "-m", model, "-f", "build/check-prompt.txt", "--ids", "--no-escape", "--log-disable"])
            want_ids = " ".join(lt.replace("[", " ").replace("]", " ").replace(",", " ").split())
            if want_ids != got_ids:
                print(f"FAIL tokenize: {prompt}\n  want {want_ids}\n  got  {got_ids}")
                fails += 1
                continue
        if gguf:
            ref = out([py, "tools/ref/gguf_ref.py", model, got_ids, str(N)])
        else:
            want_ids = out([py, "-c", "import sys; from tokenizers import Tokenizer; t = Tokenizer.from_file(sys.argv[1] + '/tokenizer.json'); "
                            "print(' '.join(map(str, t.encode(open(sys.argv[2], encoding='utf-8').read()).ids)))",
                            model, "build/check-prompt.txt"]).strip()
            if want_ids != got_ids:
                print(f"FAIL tokenize: {prompt}")
                fails += 1
                continue
            ref = out([py, "tools/ref/ref.py", model, prompt, str(N)])
        want = next((l[8:].strip() for l in ref.splitlines() if l.startswith("gen_ids ")), "")
        got = ail_ids(model, ["--kv", "f64"])
        got16 = ail_ids(model, [])
        if not want or not got:
            # A run that printed no tokens (a missing model, a crash) is a
            # failure, not two empty lists that agree.
            print(f"FAIL {prompt} (no tokens)\n  want {want or '-'}\n  got  {got or '-'}")
            fails += 1
        elif want == got and want != got16:
            v = near(want, got16, ref, margin16, rel16)
            if v:
                print(f"near {prompt} (default cache: {v})")
                nears += 1
            else:
                print(f"FAIL {prompt} (default cache)\n  want {want}\n  got  {got16}")
                fails += 1
        elif want == got:
            print(f"ok   {prompt}")
        else:
            print(f"FAIL {prompt}\n  want {want}\n  got  {got}")
            fails += 1
    if fails:
        print(f"{fails} failed")
        sys.exit(1)
    print(f"all match ({nears} near with the default cache)" if nears else "all match")


main()
