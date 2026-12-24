"""GGUF files as lists that can be changed one part at a time, and small valid ones to
start from. Standard library only."""
import random
import struct

STR, ARR = 8, 9
FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "B", 10: "Q", 11: "q", 12: "d"}
# Bytes a block and values a block, by GGUF type number.
BLOCK = {0: (4, 1), 1: (2, 1), 2: (18, 32), 3: (20, 32), 8: (34, 32), 12: (144, 256), 14: (210, 256), 30: (2, 1),
         142: (34, 128), 143: (28, 128), 100: (18, 32), 101: (17, 32), 103: (33, 32),
         114: (1312, 2048), 116: (800, 2048), 117: (1056, 2048), 129: (3104, 8192), 130: (4128, 8192), 131: (3392, 4096), 155: (1312, 4096),
         118: (672, 2048), 122: (2592, 10240), 123: (3872, 10240), 124: (5152, 10240), 125: (3232, 10240), 126: (1824, 8192),
         128: (2080, 8192), 111: (12416, 32768), 112: (16512, 32768),
         58: (34, 128), 59: (42, 128), 60: (50, 128), 61: (58, 128), 62: (66, 128), 63: (82, 128),
         64: (34, 128), 65: (42, 128), 66: (50, 128), 67: (58, 128), 68: (66, 128), 69: (82, 128)}


def pack(fmt, x):
    """`x` in `fmt`, cut to its width where it does not fit."""
    if fmt in "fd":
        return struct.pack("<" + fmt, x if isinstance(x, float) else float(max(min(x, 1e30), -1e30)))
    if isinstance(x, float):
        x = int(x) if abs(x) < 1e18 else 0
    n = struct.calcsize(fmt)
    return (x & (1 << 8 * n) - 1).to_bytes(n, "little")


def text(s):
    b = s if isinstance(s, bytes) else s.encode()
    return struct.pack("<Q", len(b)) + b


class File:
    """`meta`: [key, type, value]; an array's value is [element type, [values]].
    `tensors`: [name, dims (GGUF order), type, data], an offset fifth where it is forced."""

    def __init__(self, meta, tensors):
        self.meta, self.tensors, self.align = meta, tensors, 32
        # Counts written in place of the true ones.
        self.n_meta = self.n_tensors = None
        self.version = 3

    def value(self, t, v):
        if t == STR:
            return text(v)
        if t == ARR:
            ety, xs = v[0], v[1]
            n = v[2] if len(v) > 2 else len(xs)
            return struct.pack("<I", ety) + pack("Q", n) + b"".join(self.value(ety, x) for x in xs)
        return pack(FMT.get(t, "I"), v)

    def to_bytes(self):
        n_meta = len(self.meta) if self.n_meta is None else self.n_meta
        n_tensors = len(self.tensors) if self.n_tensors is None else self.n_tensors
        out = [b"GGUF" + struct.pack("<I", self.version) + pack("Q", n_tensors) + pack("Q", n_meta)]
        for k, t, v in self.meta:
            out.append(text(k) + struct.pack("<I", t) + self.value(t, v))
        at, body = 0, []
        for ten in self.tensors:
            name, dims, ty, data = ten[:4]
            out.append(text(name) + struct.pack("<I", len(dims)) + b"".join(pack("Q", d) for d in dims)
                       + struct.pack("<I", ty) + pack("Q", ten[4] if len(ten) > 4 else at))
            pad = -len(data) % self.align
            body.append(data + b"\0" * pad)
            at += len(data) + pad
        head = b"".join(out)
        return head + b"\0" * (-len(head) % self.align) + b"".join(body)


def parse(b):
    """The File of the valid GGUF bytes `b`."""
    at = 4

    def get(fmt):
        nonlocal at
        v = struct.unpack_from("<" + fmt, b, at)[0]
        at += struct.calcsize(fmt)
        return v

    def string():
        nonlocal at
        n = get("Q")
        at += n
        s = b[at - n:at]
        try:
            return s.decode()
        except UnicodeDecodeError:
            return s

    def value(t):
        if t == STR:
            return string()
        if t == ARR:
            ety = get("I")
            n = get("Q")
            return [ety, [value(ety) for _ in range(n)]]
        return get(FMT[t])

    version, nt, nk = get("I"), get("Q"), get("Q")
    meta = []
    for _ in range(nk):
        k = string()
        t = get("I")
        meta.append([k, t, value(t)])
    heads = []
    for _ in range(nt):
        name = string()
        dims = [get("Q") for _ in range(get("I"))]
        heads.append((name, dims, get("I"), get("Q")))
    align = next((v for k, _, v in meta if k == "general.alignment"), 32)
    base = -(-at // align) * align
    ends = sorted([h[3] for h in heads] + [len(b) - base])
    out = File(meta, [[n, d, t, b[base + o:base + next(e for e in ends if e > o)]] for n, d, t, o in heads])
    out.version, out.align = version, align
    return out


def byte_chars():
    """The character GPT-2's byte-level vocabulary writes for each byte."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    out, n = {b: chr(b) for b in keep}, 0
    for b in range(256):
        if b not in out:
            out[b], n = chr(256 + n), n + 1
    return out


CHAT = """{%- if tools %}{{- '<|im_start|>system\\n' }}{% for t in tools %}{{ t | tojson }}{% endfor %}{{- '<|im_end|>\\n' }}{% endif %}
{%- for m in messages %}{% if m.role == 'user' or loop.first %}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>' + '\\n' }}
{%- else %}{%- set ns = namespace(x=0) %}{{- '<|im_start|>' + m['role'] }}{% if m.content %}{{- '\\n' + (m.content | trim) }}{% endif %}{{- '<|im_end|>\\n' }}{% endif %}{% endfor %}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{% endif %}"""


def bpe_vocab():
    """(tokens, types, merges) of a byte-level BPE vocabulary of 300."""
    toks = list(byte_chars().values())
    merges = []
    for a, b in ["he", "ll", "th", "in", "er", "an", "on", "re", "at", "en", "or", "es", "is", "it", "ti", "nd"]:
        merges.append(f"{a} {b}")
        toks.append(a + b)
    for a, b in [("Ġ", "th"), ("he", "ll"), ("Ġ", "an"), ("Ġth", "e"), ("hell", "o"), ("in", "g")]:
        merges.append(f"{a} {b}")
        toks.append(a + b)
    types = [1] * len(toks) + [3] * 3
    toks += ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    while len(toks) < 300:
        toks.append(f"[PAD{len(toks)}]")
        types.append(5)
    return toks, types, merges


def spm_vocab():
    """(tokens, types, scores) of a SentencePiece vocabulary of 300."""
    toks = ["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(256)]
    types = [2, 3, 3] + [6] * 256
    for w in ["▁", *"abcdefghijklmnopqrstuvwxyz", "▁t", "he", "▁the", "in", "ll", "hell", "hello", "▁hello", "er", "an", "on", ".", ","]:
        toks.append(w)
        types.append(1)
    toks, types = toks[:300], types[:300]
    return toks, types, [0.0] * 259 + [-float(i) for i in range(len(toks) - 259)]


ATX = (111, 112, 114, 116, 117, 118, 122, 123, 124, 125, 126, 128, 129, 130, 131, 155)


def weights(rng, ty, dims):
    n = 1
    for d in dims:
        n *= d
    if ty == 0:
        return struct.pack(f"<{n}f", *(rng.gauss(0, 0.3) for _ in range(n)))
    if ty in (1, 30):
        return struct.pack("<H", 0x3000 if ty == 1 else 0x3E00) * n
    per, block = BLOCK[ty]
    if ty in ATX:
        # Tiles of 16 rows: 16 halves (ATX6: 32 after its first words), then codes (atx.ail).
        # Types 111 and 112: two parts for 32 rows, each its words, 16 halves 64 times as large and 16 near 1 (atx_dense.ail).
        def tile():
            b = bytearray(rng.randbytes(per))
            if ty in (111, 112):
                for end in (per // 2, per):
                    b[end - 64:end] = struct.pack("<e", 0.128) * 16 + struct.pack("<e", 1.0) * 16
                return bytes(b)
            at, k = (1664, 32) if ty == 131 else (0, 16)
            b[at:at + 2 * k] = struct.pack("<e", 0.002) * k
            return bytes(b)
        return b"".join(tile() for _ in range(n // block))
    if 58 <= ty <= 69:
        # FITQ and VTQ: the scale, then the codes (vtq.ail).
        return b"".join(struct.pack("<e", 0.002) + rng.randbytes(per - 2) for _ in range(n // block))
    if ty in (142, 143):
        return b"".join(rng.randbytes(per - 2) + struct.pack("<e", 0.01) for _ in range(n // block))
    if ty >= 100:
        # ROCmFP: the codes, then the scale bytes (rocmfp.ail).
        tail = {100: 2, 101: 1, 103: 1}[ty]
        return b"".join(rng.randbytes(per - tail) + bytes([rng.randrange(20, 28)] * tail) for _ in range(n // block))
    # Blocks of random codes; the scales have to be small numbers.
    one = {2: b"\0\x2e", 8: b"\0\x20"}.get(ty)
    if one:
        return b"".join(one + rng.randbytes(per - 2) for _ in range(n // block))
    tail = struct.pack("<ee", 0.01, 0.01) if ty == 12 else struct.pack("<e", 0.001)
    return b"".join(rng.randbytes(per - len(tail)) + tail if ty == 14 else tail + rng.randbytes(per - 4) for _ in range(n // block))


def small(arch="qwen2", ty=0, spm=False, moe=False, seed=1, pooling=0):
    """A File of architecture `arch` with random weights of GGUF type `ty`: 2 layers,
    64 wide (256 for the types of 256 values a block, 128 for FITQ and VTQ). `pooling`: an embedding model (3: a text's last token)
    or a reranker (4)."""
    rng = random.Random(seed)
    dim = 1280 if ty in (122, 123, 124, 125) else 1024 if ty in (111, 112) else 512 if ty in (126, 128, 129, 130) else 256 if ty in (12, 14, 100, 142, 143, *ATX) else 128 if 58 <= ty <= 69 else 64
    heads, kv = 4, 2
    hd, ffn = dim // heads, dim * 2
    m = [["general.architecture", STR, arch], ["general.name", STR, "small-embed" if pooling else "small"], ["general.alignment", 4, 32]]
    num = {"block_count": 2, "context_length": 512, "embedding_length": dim, "feed_forward_length": ffn,
           "attention.head_count": heads, "attention.head_count_kv": kv}
    if moe:
        num.update({"expert_count": 4, "expert_used_count": 2, "expert_feed_forward_length": dim})
    m += [[f"{arch}.{k}", 4, v] for k, v in num.items()]
    m += [[f"{arch}.attention.layer_norm_rms_epsilon", 6, 1e-6], [f"{arch}.rope.freq_base", 6, 10000.0]]
    if pooling:
        m += [[f"{arch}.pooling_type", 4, pooling]]
    if spm:
        toks, types, scores = spm_vocab()
        m += [["tokenizer.ggml.model", STR, "llama"], ["tokenizer.ggml.scores", ARR, [6, scores]]]
        bos, eos = 1, 2
    else:
        toks, types, merges = bpe_vocab()
        m += [["tokenizer.ggml.model", STR, "gpt2"], ["tokenizer.ggml.pre", STR, "qwen2"],
              ["tokenizer.ggml.merges", ARR, [STR, merges]]]
        bos, eos = toks.index("<|endoftext|>"), toks.index("<|im_end|>")
    m += [["tokenizer.ggml.tokens", ARR, [STR, toks]], ["tokenizer.ggml.token_type", ARR, [5, types]],
          ["tokenizer.ggml.bos_token_id", 4, bos], ["tokenizer.ggml.eos_token_id", 4, eos],
          ["tokenizer.ggml.add_bos_token", 7, 0], ["tokenizer.chat_template", STR, CHAT]]
    ts = []

    def t(name, *dims, ty=ty):
        ts.append([name, list(dims), ty, weights(rng, ty, dims)])

    tab = 0 if ty in ATX else ty
    t("token_embd.weight", dim, len(toks), ty=tab)
    t("output_norm.weight", dim, ty=0)
    t("output.weight", dim, len(toks), ty=tab)
    if pooling == 4:
        t("cls.output.weight", dim, 2, ty=0)
    for i in range(2):
        p = f"blk.{i}"
        t(f"{p}.attn_norm.weight", dim, ty=0)
        t(f"{p}.ffn_norm.weight", dim, ty=0)
        t(f"{p}.attn_q.weight", dim, heads * hd)
        t(f"{p}.attn_k.weight", dim, kv * hd)
        t(f"{p}.attn_v.weight", dim, kv * hd)
        t(f"{p}.attn_output.weight", heads * hd, dim)
        if arch == "qwen2":
            for k, n in (("q", heads), ("k", kv), ("v", kv)):
                t(f"{p}.attn_{k}.bias", n * hd, ty=0)
        if arch.startswith("qwen3"):
            t(f"{p}.attn_q_norm.weight", hd, ty=0)
            t(f"{p}.attn_k_norm.weight", hd, ty=0)
        if moe:
            t(f"{p}.ffn_gate_inp.weight", dim, 4, ty=0)
            t(f"{p}.ffn_gate_exps.weight", dim, dim, 4)
            t(f"{p}.ffn_up_exps.weight", dim, dim, 4)
            t(f"{p}.ffn_down_exps.weight", dim, dim, 4)
        else:
            t(f"{p}.ffn_gate.weight", dim, ffn)
            t(f"{p}.ffn_up.weight", dim, ffn)
            t(f"{p}.ffn_down.weight", ffn, dim)
    return File(m, ts)
