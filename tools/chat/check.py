#!/usr/bin/env python3
"""Chat templates: ail-llm's Jinja engine (src/llm/jinja.ail) against Python's jinja2.

    python3 tools/chat/check.py EXE [MODEL.gguf | MODEL_DIR]...   (run.sh / run.ps1 templatecheck)

1. Feature cases (CASES below): each template rendered by `EXE jinja` and by jinja2 set up as
   Hugging Face's transformers sets it up (trim_blocks, lstrip_blocks, loopcontrols, its tojson,
   raise_exception, strftime_now), with the clock fixed (AIL_LLM_NOW).
2. Each model given: its own chat template on a few conversations, `EXE template` against
   jinja2. With LLAMA_SERVER naming llama.cpp's llama-server, also against what llama.cpp
   renders (its /apply-template endpoint, `--jinja`), which is the reference that counts.

Prints one line a case and "all match" at the end, or the first difference of each mismatch.
Needs jinja2 (and the gguf package for GGUF files); they are installed with pip when missing.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone

# The clock of strftime_now: the local time now, as llama.cpp's own clock reads it while it
# renders. ail-llm reads AIL_LLM_NOW as UTC, so the local offset is added in.
NOW = int(time.time()) + int(datetime.now().astimezone().utcoffset().total_seconds())


def need(mod, pkg):
    try:
        return __import__(mod)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "--user", pkg])
        # The user site directory may not have existed when Python started.
        import importlib
        import site
        site.addsitedir(site.getusersitepackages())
        importlib.invalidate_caches()
        return __import__(mod)


jinja2 = need("jinja2", "jinja2")
from jinja2.sandbox import ImmutableSandboxedEnvironment  # noqa: E402
from jinja2.ext import loopcontrols  # noqa: E402

# The exact mode where a run names none (src/llm/auto.ail).
os.environ.setdefault("AIL_LLM_AUTO", "0")


def hf_env():
    """jinja2 as transformers' _compile_jinja_template sets it up."""

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def strftime_now(fmt):
        return datetime.fromtimestamp(NOW, timezone.utc).strftime(fmt)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = strftime_now
    return env


def py_render(src, variables):
    try:
        return hf_env().from_string(src).render(**variables)
    except Exception as e:  # noqa: BLE001
        return "ERROR: " + str(e)


def run(cmd):
    env = dict(os.environ, AIL_LLM_NOW=str(NOW))
    p = subprocess.run(cmd, capture_output=True, env=env)
    if p.returncode != 0:
        return "ERROR: " + p.stderr.decode("utf-8", "replace").strip()
    return p.stdout.decode("utf-8", "replace")


def diff(a, b):
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    return f"first difference at char {i}: ail-llm {a[i:i + 60]!r} / reference {b[i:i + 60]!r}"


MSGS = [{"role": "user", "content": "Hi there"}]
CASES = [
    ("text", "plain text\n", {}),
    ("trailing newline kept once", "a\n\n", {}),
    ("output", "{{ x }}|{{ y }}|{{ z }}|{{ n }}|{{ f }}|{{ none }}|{{ true }}", {"x": "s", "y": 3, "z": [1, "a"], "n": None, "f": 2.5}),
    ("dict print", "{{ d }}", {"d": {"a": 1, "b": "x"}}),
    ("trim_blocks", "{% if true %}\nyes\n{% endif %}\nend", {}),
    ("lstrip_blocks", "  {% if true %}\n  in\n  {% endif %}\n  {{ 'out' }}\n", {}),
    ("minus", "a  \n  {%- if true -%}  \n b  {%- endif %} c", {}),
    ("plus", "  {%+ if true %}x{% endif %}", {}),
    ("comments", "a {# note #} b\n  {#- x -#}  c", {}),
    ("for loop vars", "{% for x in xs %}{{ loop.index }}{{ loop.index0 }}{{ loop.revindex }}{{ loop.first }}{{ loop.last }}{{ loop.length }};{% endfor %}", {"xs": "abc"}),
    ("for else", "{% for x in xs %}{{ x }}{% else %}empty{% endfor %}", {"xs": []}),
    ("for filter", "{% for x in xs if x > 1 %}{{ x }}{{ loop.length }}{% endfor %}", {"xs": [1, 2, 3]}),
    ("for tuple", "{% for k, v in d.items() %}{{ k }}={{ v }},{% endfor %}", {"d": {"a": 1, "b": 2}}),
    ("for dict", "{% for k in d %}{{ k }}{% endfor %}", {"d": {"a": 1, "b": 2}}),
    ("break continue", "{% for x in xs %}{% if x == 2 %}{% continue %}{% endif %}{% if x == 4 %}{% break %}{% endif %}{{ x }}{% endfor %}", {"xs": [1, 2, 3, 4, 5]}),
    ("prev next", "{% for x in xs %}{{ loop.previtem }}<{{ x }}>{{ loop.nextitem }} {% endfor %}", {"xs": [1, 2, 3]}),
    ("set scope", "{% set a = 1 %}{% for x in xs %}{% set a = x %}{% endfor %}{{ a }}", {"xs": [5]}),
    ("set in if", "{% if true %}{% set a = 2 %}{% endif %}{{ a }}", {}),
    ("set tuple", "{% set a, b = [1, 2] %}{{ a }}{{ b }}", {}),
    ("set block", "{% set x %}hello {{ 1 + 1 }}{% endset %}[{{ x }}]", {}),
    ("namespace", "{% set ns = namespace(n=0, s='') %}{% for x in xs %}{% set ns.n = ns.n + x %}{% set ns.s = ns.s ~ x %}{% endfor %}{{ ns.n }} {{ ns.s }}", {"xs": [1, 2, 3]}),
    ("macro", "{% macro m(a, b='d', c=none) %}[{{ a }}{{ b }}{{ c }}]{% endmacro %}{{ m(1) }}{{ m(2, 'x') }}{{ m(3, c=4) }}", {}),
    ("if elif else", "{% for x in xs %}{% if x == 1 %}one{% elif x == 2 %}two{% else %}many{% endif %} {% endfor %}", {"xs": [1, 2, 3]}),
    ("ternary", "{{ 'a' if x else 'b' }}{{ 'c' if not x }}|", {"x": False}),
    ("and or", "{{ x and y }} {{ x or y }} {{ none or 'z' }} {{ 0 and 1 }}", {"x": "p", "y": ""}),
    ("compare", "{{ 1 < 2 }}{{ 'a' < 'b' }}{{ 2 >= 3 }}{{ 1 == 1.0 }}{{ 'x' != 'y' }}", {}),
    ("in", "{{ 'a' in 'cat' }}{{ 2 in [1, 2] }}{{ 'k' in d }}{{ 'z' not in d }}", {"d": {"k": 1}}),
    ("math", "{{ 7 // 2 }} {{ -7 // 2 }} {{ 7 % 3 }} {{ -7 % 3 }} {{ 7 / 2 }} {{ 2 ** 10 }} {{ 1 + 2 * 3 - 4 }} {{ 'ab' * 2 }} {{ 1.5 + 1 }}", {}),
    ("concat", "{{ 'a' ~ 1 ~ none ~ true }} {{ 'x' + 'y' }} {{ [1] + [2] }}", {}),
    ("index slice", "{{ xs[0] }}{{ xs[-1] }}{{ xs[1:] }}{{ xs[:2] }}{{ xs[::-1] }}{{ xs[::2] }}{{ s[1:3] }}{{ s[::-1] }}{{ xs[5] }}", {"xs": [1, 2, 3, 4], "s": "hello"}),
    ("attr item", "{{ m.role }} {{ m['content'] }} {{ m.nope }} {{ m.get('role') }} {{ m.get('x', 'dflt') }}", {"m": {"role": "user", "content": "c"}}),
    ("filters text", "{{ ' a b ' | trim }}|{{ 'ab' | upper }}|{{ 'AB' | lower }}|{{ 'hello world' | title }}|{{ 'hELLO' | capitalize }}|{{ 'abc' | replace('b', 'x') }}|{{ 'a b c' | wordcount }}", {}),
    ("filters list", "{{ xs | length }}{{ xs | first }}{{ xs | last }}{{ xs | join(',') }}{{ xs | reverse | list }}{{ xs | sum }}{{ [3, 1, 2] | sort }}{{ [1, 1, 2] | unique | list }}", {"xs": [1, 2, 3]}),
    ("filter default", "{{ x | default('d') }}{{ '' | default('e', true) }}{{ 'v' | d('f') }}", {}),
    ("filter tojson", "{{ x | tojson }}|{{ x | tojson(indent=2) }}|{{ 'é\"\\n' | tojson }}|{{ [] | tojson }}|{{ {} | tojson }}", {"x": {"a": [1, 2.5, None, True], "b": {"c": "d"}}}),
    ("filter items", "{% for k, v in d | items %}{{ k }}{{ v }}{% endfor %}{{ d | dictsort }}", {"d": {"b": 1, "a": 2}}),
    ("filter map select", "{{ ms | map(attribute='role') | join(',') }}|{{ ms | selectattr('role', 'equalto', 'user') | list | length }}|{{ ms | rejectattr('role', 'equalto', 'user') | map(attribute='content') | list }}|{{ [1, 2, 3, 4] | select('even') | list }}", {"ms": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}),
    ("filter indent int string", "{{ 'a\\nb\\n\\nc' | indent(2) }}|{{ 'a\\nb' | indent(2, true) }}|{{ '12' | int + 1 }}|{{ 3 | string }}|{{ 2.567 | round(2) }}|{{ -3 | abs }}", {}),
    ("tests", "{{ x is defined }}{{ y is defined }}{{ y is undefined }}{{ n is none }}{{ s is string }}{{ 1 is number }}{{ d is mapping }}{{ xs is iterable }}{{ xs is sequence }}{{ 3 is odd }}{{ 4 is even }}{{ 9 is divisibleby 3 }}{{ x is not none }}{{ true is boolean }}{{ 1.5 is float }}{{ 1 is integer }}", {"x": 1, "n": None, "s": "a", "d": {}, "xs": [1]}),
    ("string methods", "{{ s.startswith('he') }}{{ s.endswith(('x', 'lo')) }}|{{ '  a  '.strip() }}|{{ 'xxaxx'.strip('x') }}|{{ ' a '.lstrip() }}|{{ ' a '.rstrip() }}|{{ 'a,b,,c'.split(',') }}|{{ ' a  b '.split() }}|{{ 'a,b,c'.split(',', 1) }}|{{ 'a,b,c'.rsplit(',', 1) }}|{{ s.upper() }}{{ s.replace('l', 'L') }}|{{ s.find('l') }}{{ s.count('l') }}|{{ '-'.join(['a', 'b']) }}", {"s": "hello"}),
    ("think split", "{% set c = m.split('</think>')[-1].lstrip('\\n') %}[{{ c }}]", {"m": "<think>\nx\n</think>\n\nanswer"}),
    ("dict list literals", "{% set d = {'a': 1, 'b': [1, (2, 3)]} %}{{ d.b }}{{ d['a'] }}{{ (1, 2) }}{{ [] }}", {}),
    ("range", "{% for i in range(3) %}{{ i }}{% endfor %}{{ range(1, 7, 2) | list }}", {}),
    ("strftime_now", "{{ strftime_now('%d %b %Y') }} {{ strftime_now('%Y-%m-%d') }} {{ strftime_now is defined }}", {}),
    ("raise_exception", "{{ raise_exception('nope') }}", {}),
    ("raw", "{% raw %}{{ not rendered }}{% endraw %}", {}),
    ("strings", "{{ 'it\\'s' }} {{ \"say \\\"hi\\\"\" }} {{ 'a\\tb' }} {{ 'x' 'y' }}", {}),
    ("loop in macro", "{% macro row(xs) %}{% for x in xs %}<{{ x }}>{% endfor %}{% endmacro %}{{ row([1, 2]) }}{{ row('ab') }}", {}),
    ("nested loops", "{% for a in [1, 2] %}{% for b in [3, 4] %}{{ loop.index }}{{ a }}{{ b }} {% endfor %}{{ loop.index }};{% endfor %}", {}),
    ("spread filter-block format", "{{ dict(a=2, **{'b': 1}) }}{% filter trim | upper %}  a b {% endfilter %}|{{ '<{}|{}>'.format(1, 'a') }}{{ [3, 1, 2] | min }}{{ [3, 1, 2] | max }}{{ dict([('x', 1)]).x }}", {}),
    ("int keys", "{% for k, v in {16: 'x', 2: 'y'} | dictsort %}{{ k + 1 }}{{ v }}{% endfor %}{{ {0: 'z'}[0] }}{{ {0: 'z'} }}", {}),
    ("tojson options", "{{ d | tojson(separators=(',', ':')) }}{{ s | tojson(ensure_ascii=True) }}{{ d | tojson(False, 1) }}", {"d": {"b": 1}, "s": "é😀"}),
    ("chatml", "{%- for message in messages %}{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}", {"messages": MSGS, "add_generation_prompt": True}),
]

TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Get the \"weather\" in a city.", "parameters": {
        "type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "unit": {"type": "string", "enum": ["C", "F"]}}, "required": ["city"]}}},
]

CONVERSATIONS = [
    ("user", [{"role": "user", "content": "Write a haiku about the sea."}]),
    ("system+user", [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi!"}]),
    ("multi-turn", [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "<think>\nsimple\n</think>\n\n4"},
        {"role": "user", "content": "  And 3+3?  "},
    ]),
    ("unicode", [{"role": "user", "content": "Ünïcödé — 日本語 \"quotes\" and \\back\\slashes\n\ttabs"}]),
]

# Conversations with tools and calls, compared with llama-server only: jinja2 alone does not say
# how a template wants a call's arguments.
CALL = {"type": "function", "id": "call00001", "function": {"name": "get_weather", "arguments": "{\"city\": \"São Paulo\"}"}}
TOOL_CONVERSATIONS = [
    ("tools", {"messages": [{"role": "user", "content": "Weather in Rome?"}], "tools": TOOLS}),
    ("tool call and result", {"messages": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Weather?"},
        {"role": "assistant", "content": None, "tool_calls": [CALL]},
        {"role": "tool", "tool_call_id": "call00001", "name": "get_weather", "content": "{\"temp\": 21}"},
    ], "tools": TOOLS}),
]


def gguf_meta(path):
    gguf = need("gguf", "gguf")
    r = gguf.GGUFReader(path)

    def field(name):
        f = r.fields.get(name)
        if f is None:
            return None
        v = f.parts[f.data[0]]
        return bytes(v).decode("utf-8") if f.types[0] == gguf.GGUFValueType.STRING else v.tolist()[0]

    tokens = r.fields["tokenizer.ggml.tokens"]

    def tok(i):
        return bytes(tokens.parts[tokens.data[i]]).decode("utf-8", "replace")

    bos = field("tokenizer.ggml.bos_token_id")
    eos = field("tokenizer.ggml.eos_token_id")
    add_bos = field("tokenizer.ggml.add_bos_token")
    if add_bos is None:
        # llama.cpp's default: SentencePiece tokenizers and the Llama 3 pre-tokenizer put a BOS first.
        kind = field("tokenizer.ggml.model")
        add_bos = kind == "llama" or (kind == "gpt2" and field("tokenizer.ggml.pre") in LLAMA3_PRES)
    return {
        "template": field("tokenizer.chat_template") or "",
        "bos": tok(bos) if bos is not None else "",
        "eos": tok(eos) if eos is not None else "",
        "add_bos": bool(add_bos),
    }


# The pre-tokenizers for which llama.cpp's llama-vocab.cpp sets add_bos (not dbrx or smaug-bpe:
# OLMo 2's files, pre dbrx, get no BOS and keep the template's leading bos_token text).
LLAMA3_PRES = {"llama3", "llama-v3", "llama-bpe", "falcon3", "falcon-h1", "midm-2.0", "jina-v5-nano", "lfm2",
               "tekken", "pixtral", "tekken-num3", "chameleon", "nemotron-3.5-embed"}


def dir_meta(path):
    cfg = json.load(open(os.path.join(path, "tokenizer_config.json"), encoding="utf-8"))
    tpl = cfg.get("chat_template") or ""
    p = os.path.join(path, "chat_template.jinja")
    if os.path.exists(p):
        tpl = open(p, encoding="utf-8").read()
    if isinstance(tpl, list):
        tpl = next((t["template"] for t in tpl if t.get("name") == "default"), tpl[0]["template"])

    def text(v):
        return v.get("content", "") if isinstance(v, dict) else (v or "")

    return {"template": tpl, "bos": text(cfg.get("bos_token")), "eos": text(cfg.get("eos_token")),
            "add_bos": bool(cfg.get("add_bos_token", False))}


def py_chat(meta, msgs):
    if not meta["template"]:
        return "ERROR: no chat template"
    v = {"messages": msgs, "add_generation_prompt": True, "bos_token": meta["bos"], "eos_token": meta["eos"]}
    needle = "<System Needle>"
    probe = py_render(meta["template"], dict(v, messages=[{"role": "system", "content": needle}, {"role": "user", "content": "Hey"}]))
    out = py_render(meta["template"], v)
    if needle not in probe and any(m["role"] == "system" for m in msgs):
        # The template has no system role (llama.cpp's supports_system_role probe): the system text
        # goes before the first user message's.
        merged, pending = [], ""
        for m in msgs:
            if m["role"] == "system":
                pending = m["content"] if not pending else pending + "\n" + m["content"]
            elif m["role"] == "user" and pending:
                merged.append({"role": "user", "content": pending + ("\n" + m["content"] if m["content"] else "")})
                pending = ""
            else:
                merged.append(m)
        v["messages"] = merged
        out = py_render(meta["template"], v)
    if meta["add_bos"] and meta["bos"] and out.startswith(meta["bos"]):
        out = out[len(meta["bos"]):]
    return out


def free_port():
    """A port no one listens on now (another llama-server on a fixed port would answer for its own model)."""
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    """llama.cpp's llama-server on one model, for its /apply-template."""

    def __init__(self, exe, model, port):
        self.url = f"http://127.0.0.1:{port}"
        self.p = subprocess.Popen([exe, "-m", model, "--jinja", "--port", str(port), "-c", "512", "-ngl", "0"],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # LLAMA_SERVER_WAIT: half-seconds to wait for it to load (a big file on a busy machine).
        for _ in range(int(os.environ.get("LLAMA_SERVER_WAIT", "240"))):
            if self.p.poll() is not None:
                break
            try:
                urllib.request.urlopen(self.url + "/health", timeout=1)
                return
            except Exception:  # noqa: BLE001
                time.sleep(0.5)
        self.close()
        raise RuntimeError("llama-server did not start")

    def render(self, msgs):
        req = urllib.request.Request(self.url + "/apply-template", data=json.dumps(msgs if isinstance(msgs, dict) else {"messages": msgs}).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            return json.load(urllib.request.urlopen(req, timeout=60))["prompt"]
        except Exception as e:  # noqa: BLE001
            return "ERROR: " + str(e)

    def close(self):
        self.p.terminate()
        self.p.wait()


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: check.py EXE [MODEL.gguf | MODEL_DIR]...")
    exe = sys.argv[1]
    bad = 0
    tmp = tempfile.mkdtemp()
    for name, src, variables in CASES:
        tp = os.path.join(tmp, "t.jinja")
        vp = os.path.join(tmp, "v.json")
        with open(tp, "w", encoding="utf-8", newline="") as f:
            f.write(src)
        with open(vp, "w", encoding="utf-8") as f:
            json.dump(variables, f)
        got = run([exe, "jinja", tp, vp])
        want = py_render(src, variables)
        ok = got == want or (got.startswith("ERROR") and want.startswith("ERROR"))
        print(f"{'ok ' if ok else 'BAD'} case {name}" + ("" if ok else f": {diff(got, want)}"))
        bad += not ok
    server_exe = os.environ.get("LLAMA_SERVER", "")
    for i, model in enumerate(sys.argv[2:]):
        meta = gguf_meta(model) if model.endswith(".gguf") else dir_meta(model)
        srv = None
        if server_exe and model.endswith(".gguf"):
            try:
                srv = Server(server_exe, model, free_port())
            except RuntimeError:
                # A model llama.cpp cannot load (an encoder-decoder, say) is compared with jinja2 only.
                print(f"--  {os.path.basename(model)}: llama-server did not start; jinja2 only")
        try:
            for cname, msgs in CONVERSATIONS + (TOOL_CONVERSATIONS if srv else []):
                mp = os.path.join(tmp, "m.json")
                with open(mp, "w", encoding="utf-8") as f:
                    json.dump(msgs, f)
                got = run([exe, "template", model, "--messages", mp])
                refs = [("jinja2", py_chat(meta, msgs))] if isinstance(msgs, list) else []
                if srv:
                    refs.append(("llama.cpp", srv.render(msgs)))
                for rname, want in refs:
                    ok = got == want or (got.startswith("ERROR") and want.startswith("ERROR"))
                    print(f"{'ok ' if ok else 'BAD'} {os.path.basename(model)} {cname} vs {rname}" + ("" if ok else f": {diff(got, want)}"))
                    bad += not ok
        finally:
            if srv:
                srv.close()
    print("all match" if bad == 0 else f"{bad} differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
