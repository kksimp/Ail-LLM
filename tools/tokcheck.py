#!/usr/bin/env python3
# Tokenizer check: ail-llm's ids against llama.cpp's for GGUF files, or Hugging Face's for
# model directories (tokenizer.json), text by text over tools/tok-cases.txt (llama.cpp's
# test format: texts between "__ggml_vocab_test__" lines). For FILE.gguf it also checks
# FILE.gguf.inp / FILE.gguf.out when they are there (llama.cpp's models/ggml-vocab-*.gguf).
#   tools/tokcheck.py MODEL... [--cases FILE]
# LLAMA_TOKENIZE names llama.cpp's llama-tokenize (needed for GGUF files).
import os, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WIN = os.name == "nt"
BIN = os.path.join(ROOT, "build", "ail-llm.exe" if WIN else "ail-llm")
SEP = "\n__ggml_vocab_test__\n"


def split_cases(raw):
    out, pos = [], 0
    while pos < len(raw):
        nxt = raw.find(SEP, pos)
        if nxt < 0:
            out.append(raw[pos:])
            break
        out.append(raw[pos:nxt])
        pos = nxt + len(SEP)
    return out


def ail_cases(model, path):
    p = subprocess.run([BIN, "tokenize", model, path, "--cases"], capture_output=True)
    if p.returncode != 0:
        sys.exit(f"ail-llm tokenize failed on {model}:\n{p.stderr.decode('utf-8', 'replace')}")
    return [l.strip() for l in p.stdout.decode("utf-8").splitlines()]


def ail_prompt(model, path):
    p = subprocess.run([BIN, "tokenize", model, path], capture_output=True)
    return p.stdout.decode("utf-8").strip()


def llama_ids(model, path, bos):
    # Special tokens are parsed by default (llama.cpp b12973 has only --no-parse-special).
    cmd = [os.environ["LLAMA_TOKENIZE"], "-m", model, "-f", path, "--ids", "--log-disable", "--no-escape"]
    if not bos:
        cmd.append("--no-bos")
    p = subprocess.run(cmd, capture_output=True)
    s = p.stdout.decode("utf-8", "replace")
    return " ".join(s.replace("[", " ").replace("]", " ").replace(",", " ").split())


def hf_ids(model, text, special):
    from tokenizers import Tokenizer
    tok = hf_ids.cache.get(model)
    if tok is None:
        tok = hf_ids.cache[model] = Tokenizer.from_file(os.path.join(model, "tokenizer.json"))
    return " ".join(str(i) for i in tok.encode(text, add_special_tokens=special).ids)


hf_ids.cache = {}


def check(model, cases_path):
    raw = open(cases_path, encoding="utf-8", newline="").read()
    cases = split_cases(raw)
    got = ail_cases(model, cases_path)
    if len(got) != len(cases):
        print(f"FAIL {model}: {len(cases)} texts, ail-llm gave {len(got)} lines")
        return 1
    gguf = model.endswith(".gguf")
    fails = 0
    tmp = tempfile.mkdtemp()
    for i, text in enumerate(cases):
        path = os.path.join(tmp, f"case{i}.txt")
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        want = llama_ids(model, path, False) if gguf else hf_ids(model, text, False)
        if want != got[i]:
            fails += 1
            print(f"FAIL {os.path.basename(model)} text {i} {text[:60]!r}\n  want {want}\n  got  {got[i]}")
    # The whole prompt with BOS and EOS as the model adds them, on a few texts.
    for i in (9, 13, 21):
        if i >= len(cases):
            continue
        path = os.path.join(tmp, f"case{i}.txt")
        want = llama_ids(model, path, True) if gguf else hf_ids(model, cases[i], True)
        g = ail_prompt(model, path)
        # llama-tokenize turns every special token off when the model adds no BOS, so a
        # model that adds only an EOS (T5) shows no EOS there; llama.cpp's runs do add it.
        if gguf and want == llama_ids(model, path, False) and g.split()[:-1] == want.split() and g != want:
            print(f"note {os.path.basename(model)} prompt {i}: EOS {g.split()[-1]} added; llama-tokenize adds no special token without a BOS")
            continue
        if want != g:
            fails += 1
            print(f"FAIL {os.path.basename(model)} prompt {i} {cases[i][:60]!r}\n  want {want}\n  got  {g}")
    inp, outp = model + ".inp", model + ".out"
    if gguf and os.path.exists(inp) and os.path.exists(outp):
        want = [l.strip() for l in open(outp, encoding="utf-8").read().splitlines()]
        gin = ail_cases(model, inp)
        texts = split_cases(open(inp, encoding="utf-8", newline="").read())
        for i, (w, g) in enumerate(zip(want, gin)):
            if w != g:
                fails += 1
                print(f"FAIL {os.path.basename(model)} golden {i} {texts[i][:60]!r}\n  want {w}\n  got  {g}")
        if len(want) != len(gin):
            fails += 1
            print(f"FAIL {os.path.basename(model)} golden: {len(want)} lines, ail-llm gave {len(gin)}")
    print(f"{'ok  ' if fails == 0 else 'FAIL'} {model}: {len(cases)} texts, {fails} differ")
    return fails


def main():
    args = sys.argv[1:]
    cases = os.path.join(ROOT, "tools", "tok-cases.txt")
    if "--cases" in args:
        k = args.index("--cases")
        cases = args[k + 1]
        del args[k:k + 2]
    if not args:
        sys.exit("usage: tools/tokcheck.py MODEL... [--cases FILE]")
    if any(not m.endswith(".gguf") for m in args):
        try:
            import tokenizers  # noqa: F401
        except ImportError:
            # The Hugging Face reference lives in .venv-ref (as tools/check.py makes it).
            venv = os.path.join(ROOT, ".venv-ref")
            py = os.path.join(venv, "Scripts", "python.exe") if WIN else os.path.join(venv, "bin", "python")
            if not os.path.exists(py):
                subprocess.check_call([sys.executable, "-m", "venv", venv])
            if subprocess.call([py, "-c", "import tokenizers"], stderr=subprocess.DEVNULL) != 0:
                subprocess.check_call([py, "-m", "pip", "-q", "--disable-pip-version-check", "--no-cache-dir",
                                       "install", "tokenizers"])
            sys.exit(subprocess.call([py, os.path.abspath(__file__)] + sys.argv[1:]))
    total = sum(check(m, cases) for m in args)
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
