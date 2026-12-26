"""The inputs that once stopped ail-llm on an internal check, each as the smallest change to a
small valid model that shows it, with a part of the message it has to end in now ("": an answer
is right too). `python3 tools/fuzz/files.py BIN --kept` runs them."""
import json
import math
import random
import struct

import gguf_file as gf

BIG = 1 << 62


def head(*parts):
    """A GGUF file's first bytes: version 3, then `parts` as 64-bit numbers or bytes."""
    return b"GGUF" + struct.pack("<I", 3) + b"".join(p if isinstance(p, bytes) else struct.pack("<Q", p) for p in parts)


def gguf(change, *a, **k):
    f = gf.small(*a, **k)
    change(f)
    return f.to_bytes()


def put(key, value, ty=None):
    def go(f):
        for m in f.meta:
            if m[0] == key:
                m[1:] = [m[1] if ty is None else ty, value]
                return
        f.meta.append([key, 4 if ty is None else ty, value])
    return go


def atx_gate(f):
    """Makes a FITQ mixture's first `ffn_gate_exps` an ATX one."""
    t = next(t for t in f.tensors if t[0] == "blk.0.ffn_gate_exps.weight")
    t[2], t[3] = 116, gf.weights(random.Random(1), 116, t[1])


def template(t):
    return lambda: gguf(put("tokenizer.chat_template", t))


def tensor(name, dims=None, data=None, off=None):
    def go(f):
        t = next(t for t in f.tensors if t[0] == name)
        if dims is not None:
            t[1] = dims
        if data is not None:
            t[3] = data * (len(t[3]) // len(data))
        if off is not None:
            t.append(off)
    return go


def scale(name, n):
    """The first scale of a Q8_0 matrix, 2 bytes `n`."""
    def go(f):
        t = next(t for t in f.tensors if t[0] == name)
        t[3] = n + t[3][2:]
    return go


def field(k, v):
    def go(f):
        setattr(f, k, v)
    return go


def directory(name, change, *kind):
    """The files of the small MLX directory with JSON file `name` changed."""
    def make():
        import files
        d = files.mlx_dir(1, *kind)
        x = json.loads(d[name])
        r = change(x)
        d[name] = r if isinstance(r, (str, bytes)) else json.dumps(x)
        return d
    return make


def member(key, value):
    def go(x):
        for k in key[:-1]:
            x = x[k]
        x[key[-1]] = value
    return go


def signs(how):
    """The folded Qwen 3.5 directory with a delta net's signs not numbers, or fewer than its columns."""
    def make():
        import files
        d = files.mlx_dir(1, "prism_hadamard_qwen35", 2)
        x = json.loads(d["head"])
        at = x["model.layers.0.linear_attn.in_proj_qkv.signs"]
        i = at["data_offsets"][0]
        if how == "nan":
            d["body"] = d["body"][:i] + b"\0\0\xc0\x7f" + d["body"][i + 4:]
        else:
            at["shape"], at["data_offsets"] = [32], [i, i + 128]
        d["head"] = json.dumps(x)
        return d
    return make


def raw_head(n=None, body=None, kind=()):
    def make():
        import files
        d = files.mlx_dir(1, *kind)
        if n is not None:
            d["n"] = n
        if body is not None:
            d["body"] = d["body"][:body]
        return d
    return make


def not_numbers(name, *kind):
    """The files of the small MLX directory with tensor `name` full of F16 NaNs."""
    def make():
        import files
        d = files.mlx_dir(1, *kind)
        a, b = json.loads(d["head"])[name]["data_offsets"]
        d["body"] = d["body"][:a] + b"\0\x7e" * ((b - a) // 2) + d["body"][b:]
        return d
    return make


NAN, INF = struct.pack("<f", math.nan), struct.pack("<f", math.inf)
Q = "model.layers.0.self_attn.q_proj"

# (name, a function that makes the file's bytes or the directory's files, part of the message)
FILES = [
    # GGUF headers, a few bytes each.
    ("a file of 4 bytes", lambda: b"GGUF", "GGUF"),
    ("2^62 tensors", lambda: head(BIG, 0), "GGUF"),
    ("2^62 settings", lambda: head(0, BIG), "GGUF"),
    ("a key of 2^63 - 1 bytes", lambda: head(0, 1, (1 << 63) - 1), "GGUF"),
    ("a key of -1 bytes", lambda: head(0, 1, (1 << 64) - 1), "GGUF"),
    ("a list of 2^61 integers", lambda: head(0, 1, 1, b"a" + struct.pack("<II", 9, 5), 1 << 61), "GGUF"),
    ("an alignment of 2^63 - 1", lambda: gguf(put("general.alignment", (1 << 63) - 1, 10)), "alignment"),
    ("a shape past 64 bits", lambda: gguf(tensor("blk.0.attn_k.bias", dims=[BIG, 8])), "shape"),
    ("a tensor of 2^62 numbers", lambda: gguf(tensor("blk.0.attn_k.bias", dims=[BIG])), "blk.0.attn_k.bias"),
    ("an offset of 2^63 - 1", lambda: gguf(tensor("blk.0.attn_k.bias", off=(1 << 63) - 1)), "blk.0.attn_k.bias"),
    ("a shape of 32 dimensions", lambda: gguf(tensor("blk.0.ffn_norm.weight", dims=[1] * 31 + [64])), "blk.0.ffn_norm.weight"),
    ("an empty norm", lambda: gguf(tensor("output_norm.weight", dims=[0])), "output_norm.weight"),
    ("rows that end inside a block", lambda: gguf(tensor("blk.0.ffn_up.weight", dims=[16, 512]), ty=8), "blocks"),
    # Settings that do not go with the weights or each other.
    ("no layers", lambda: gguf(put("qwen2.block_count", 0)), "block_count"),
    ("2^31 layers", lambda: gguf(put("qwen2.block_count", 1 << 31)), "block_count"),
    ("a width of text", lambda: gguf(put("qwen2.embedding_length", "a", 8)), "embedding_length"),
    ("a width of 65", lambda: gguf(put("qwen2.embedding_length", 65)), "expected"),
    ("no heads", lambda: gguf(put("qwen2.attention.head_count", 0)), "heads"),
    ("-1 heads", lambda: gguf(put("qwen2.attention.head_count", -1, 5)), "head"),
    ("2^63 - 1 heads", lambda: gguf(put("qwen2.attention.head_count", (1 << 63) - 1, 10)), "head_count"),
    ("2^31 key heads", lambda: gguf(put("qwen2.attention.head_count_kv", 1 << 31)), "head_count_kv"),
    ("3 key heads for 4", lambda: gguf(put("qwen2.attention.head_count_kv", 3)), "heads"),
    ("heads of 15 features", lambda: gguf(put("qwen2.attention.key_length", 15)), "15"),
    ("a norm's epsilon that is no number", lambda: gguf(put("qwen2.attention.layer_norm_rms_epsilon", math.nan)), "no number"),
    ("a rotation base of 0", lambda: gguf(put("qwen2.rope.freq_base", 0.0)), ""),
    ("5 experts of 4", lambda: gguf(put("qwen3moe.expert_used_count", 5), "qwen3moe", 2, moe=True), "experts"),
    ("3 groups of 4 experts", lambda: gguf(put("qwen3moe.expert_group_count", 3), "qwen3moe", 2, moe=True), "groups"),
    # Matrices and vectors of other sizes.
    ("a swapped query matrix", lambda: gguf(tensor("blk.0.attn_k.weight", dims=[32, 64])), "attn_k"),
    ("a swapped MLP matrix", lambda: gguf(tensor("blk.0.ffn_up.weight", dims=[128, 64]), ty=8), "ffn_up"),
    ("an output head of no columns", lambda: gguf(tensor("output.weight", dims=[0, 64])), "output"),
    ("a norm of 63 numbers", lambda: gguf(tensor("blk.0.attn_norm.weight", dims=[63])), "attention norm"),
    ("a bias of 8 numbers", lambda: gguf(tensor("blk.0.attn_k.bias", dims=[8])), "attn_k"),
    ("a router of 32 columns", lambda: gguf(tensor("blk.0.ffn_gate_inp.weight", dims=[32, 4]), "qwen3moe", 2, moe=True), "ffn_gate_inp"),
    # A turned (ATX) file is a good one.
    ("4-bit ATX experts", lambda: gguf(lambda f: None, "qwen3moe", 117, moe=True), ""),
    ("4-bit VTQ experts", lambda: gguf(lambda f: None, "qwen3moe", 68, moe=True), ""),
    ("3.5-bit FITQ experts", lambda: gguf(lambda f: None, "qwen3moe", 61, moe=True), ""),
    ("experts of both kinds of turned types", lambda: gguf(atx_gate, "qwen3moe", 61, moe=True), ""),
    # Weights that are not numbers.
    ("a norm that is not a number", lambda: gguf(tensor("blk.0.attn_norm.weight", data=NAN)), "not a number"),
    ("a matrix that is not a number", lambda: gguf(tensor("blk.0.attn_q.weight", data=NAN)), "scores are not numbers"),
    ("an endless matrix", lambda: gguf(tensor("blk.0.ffn_down.weight", data=INF)), "scores are not numbers"),
    ("a norm that is not a number before FITQ experts", lambda: gguf(tensor("blk.0.ffn_norm.weight", data=NAN), "qwen3moe", 61, moe=True), "not"),
    ("a block's scale that is not a number", lambda: gguf(scale("blk.0.attn_q.weight", b"\0\x7e"), ty=8), "scores are not numbers"),
    # Vocabularies.
    ("a token type of 33", lambda: gguf(lambda f: next(m for m in f.meta if m[0].endswith("token_type"))[2][1].__setitem__(12, 33)), ""),
    ("a token type of -1", lambda: gguf(lambda f: next(m for m in f.meta if m[0].endswith("token_type"))[2][1].__setitem__(12, -1)), ""),
    # Chat templates.
    ("a template that adds past 64 bits", template("{{ 9223372036854775807 + 1 }}"), "64 bits"),
    ("a template that raises past 64 bits", template("{{ 9 ** 9 ** 9 }}"), "64 bits"),
    ("a template that repeats a text 10^11 times", template("{{ 'x' * 100000000000 }}"), "bytes"),
    ("a template that doubles a text 60 times", template("{% set ns = namespace(s='x') %}{% for i in range(60) %}{% set ns.s = ns.s + ns.s %}{% endfor %}"), "bytes"),
    ("a template that counts to 10^12", template("{{ range(1000000000000) | list }}"), "range"),
    ("a template of 10^10 rounds", template("{% for i in range(100000) %}{% for j in range(100000) %}{% endfor %}{% endfor %}"), "steps"),
    ("a template of 20,000 brackets", template("{{ " + "(" * 20000 + "1" + ")" * 20000 + " }}"), "deep"),
    ("a template of 50,000 nots", template("{{ " + "not " * 50000 + "1 }}"), "deep"),
    ("a template of 5,000 ifs", template("{% if 1 %}" * 5000 + "{% endif %}" * 5000), "deep"),
    ("a macro that calls itself", template("{% macro f(x) %}{{ f(x) }}{% endmacro %}{{ f(1) }}"), "deep"),
    ("a list in itself", template("{% set l = [] %}{% set _ = l.append(l) %}{{ l }}"), ""),
    ("a template that indents by 10^9", template("{{ messages | tojson(indent=1000000000) }}"), "indent"),
    ("a template that replaces nothing", template("{{ 'abc'.replace('', 'x', -1) }}"), ""),
    # Safetensors directories.
    ("a header of 2^63 - 1 bytes", raw_head(n=(1 << 63) - 1), "header"),
    ("a header of -1 bytes", raw_head(n=-1), "header"),
    ("a body cut short", raw_head(body=100), "past the end"),
    ("a 3-bit model whose weights are cut", raw_head(body=20000, kind=("llama", 3)), "error: "),
    ("a query head count of 0", directory("config.json", member(["num_attention_heads"], 0), "qwen3"), "num_attention_heads: 0"),
    ("a width of 1e300 after a multiplier", directory("config.json", member(["block_ffn_dim_multiplier"], 1e300), "lfm2"), "error: "),
    ("offsets of 1e30", directory("head", member([Q + ".weight", "data_offsets"], [1e30, 1e31])), Q),
    ("offsets below zero", directory("head", member([Q + ".weight", "data_offsets"], [-8, 2040])), Q),
    ("offsets the wrong way", directory("head", member([Q + ".weight", "data_offsets"], [2048, 0])), Q),
    ("a shape of 1e30", directory("head", member([Q + ".weight", "shape"], [1e30, 8])), Q),
    ("a shape of one dimension", directory("head", member([Q + ".weight", "shape"], [512])), Q),
    ("a shape of no dimension", directory("head", member([Q + ".weight", "shape"], [])), Q),
    ("scales of another shape", directory("head", member([Q + ".scales", "shape"], [1, 64])), "0-bit weights"),
    ("a header of 200,000 brackets", directory("head", lambda x: "[" * 200000), "not JSON"),
    # MiniMax M3: blocks picked by scores, a shared expert beside the others.
    ("NVFP4 experts and a shared one", directory("config.json", lambda x: None, "minimax_m3_vl", "nvfp4"), ""),
    ("an indexer that is not a number", not_numbers("model.layers.1.self_attn.index_q_proj.scales", "minimax_m3_vl"), ""),
    ("an indexer that picks nothing", directory("config.json", member(["text_config", "sparse_attention_config", "sparse_topk_blocks"], 0), "minimax_m3_vl"), "indexer"),
    ("1e30 layers", directory("config.json", member(["num_hidden_layers"], 1e30)), "num_hidden_layers: 1e+30"),
    ("2^31 layers, MLX", directory("config.json", member(["num_hidden_layers"], 1 << 31)), "num_hidden_layers"),
    ("no heads, MLX", directory("config.json", member(["num_attention_heads"], 0)), "num_attention_heads"),
    ("no key heads, MLX", directory("config.json", member(["num_key_value_heads"], 0)), "num_key_value_heads"),
    ("2^40 loops", directory("config.json", member(["num_loops"], 1 << 40), "nanbeige"), "num_loops"),
    ("1e30 loops", directory("config.json", member(["num_loops"], 1e30), "nanbeige"), ""),
    ("a window of 1e30", directory("config.json", member(["sliding_window"], 1e30), "mellum"), "sliding_window"),
    ("a rotation of 1e308 of a head", directory("config.json", member(["rope_parameters", "partial_rotary_factor"], 1e308), "qwen3_5_text"), "rope.dimension_count"),
    ("signs that are no numbers", signs("nan"), "signs"),
    ("a folded net's rest of odd width", signs("cut"), "in_proj_a"),
    ("weights of 0 bits", directory("config.json", member(["quantization", "bits"], 0)), ""),
    ("groups of 0", directory("config.json", member(["quantization", "group_size"], 0)), "group"),
    ("1e30 positions", directory("config.json", member(["max_position_embeddings"], 1e30)), ""),
    ("a token id past the embeddings", directory("tokenizer.json", lambda x: next(t for t in x["added_tokens"] if t["content"] == "<|im_end|>").__setitem__("id", 65535)), "not one of this model's"),
    ("a token id of 1e30", directory("tokenizer.json", member(["added_tokens", 0, "id"], 1e30)), ""),
    ("a token id of 400 digits", directory("tokenizer.json", lambda x: json.dumps(x).replace('"id": 278', '"id": ' + "9" * 400)), ""),
    ("a top_k of 1e30", directory("generation_config.json", member(["top_k"], 1e30)), ""),
]
