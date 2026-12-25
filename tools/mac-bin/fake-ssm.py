#!/usr/bin/env python3
"""fake-ssm.py OUT.gguf: a recurrent test model of real size (24 layers of 768, 128 states) with random weights,
about 120 MB, for timing only. Its text is noise. Plain Python, nothing to install; the same bytes on every machine."""
import random, struct, sys

R = random.Random(7)
D, DI, DS, NH, NL, NV = 768, 1536, 128, 24, 24, 32000
S = lambda s: struct.pack("<Q", len(s.encode())) + s.encode()
U32, I32, F32, BOOL, STR, ARR = 4, 5, 6, 7, 8, 9


def kv(k, t, v, et=None):
    b = S(k) + struct.pack("<I", t)
    if t == ARR:
        b += struct.pack("<IQ", et, len(v))
        return b + (b"".join(map(S, v)) if et == STR else struct.pack("<%di" % len(v), *v))
    return b + (S(v) if t == STR else struct.pack({U32: "<I", F32: "<f", BOOL: "<?"}[t], v))


# GPT-2's letters for the 256 bytes, then filler words.
bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
cs = bs + [256 + i for i in range(256 - len(bs))]
bs += [b for b in range(256) if b not in bs]
toks = [chr(c) for _, c in sorted(zip(bs, cs))] + ["w%d" % i for i in range(NV - 256)]
a = "mamba2."
kvs = [kv("general.architecture", STR, "mamba2"), kv("general.name", STR, "random weights, for timing"),
       kv(a + "context_length", U32, 1048576), kv(a + "embedding_length", U32, D), kv(a + "feed_forward_length", U32, 0),
       kv(a + "attention.head_count", U32, 0), kv(a + "block_count", U32, NL), kv(a + "ssm.conv_kernel", U32, 4),
       kv(a + "ssm.inner_size", U32, DI), kv(a + "ssm.state_size", U32, DS), kv(a + "ssm.time_step_rank", U32, NH),
       kv(a + "ssm.group_count", U32, 1), kv(a + "attention.layer_norm_rms_epsilon", F32, 1e-5),
       kv("general.file_type", U32, 7), kv("general.quantization_version", U32, 2),
       kv("tokenizer.ggml.model", STR, "gpt2"), kv("tokenizer.ggml.pre", STR, "olmo"),
       kv("tokenizer.ggml.tokens", ARR, toks, STR), kv("tokenizer.ggml.token_type", ARR, [1] * NV, I32),
       kv("tokenizer.ggml.merges", ARR, ["w 1"], STR), kv("tokenizer.ggml.bos_token_id", U32, NV - 1),
       kv("tokenizer.ggml.eos_token_id", U32, NV - 1), kv("tokenizer.ggml.add_bos_token", BOOL, False)]


def f32(n, lo, hi):
    return struct.pack("<%df" % n, *[R.uniform(lo, hi) for _ in range(n)])


def q8(n, sd):
    # Blocks of a half-precision scale and 32 signed bytes: rows of uniform numbers, deviation about `sd`.
    sc = struct.pack("<e", sd * 1.732 / 127)
    r = R.randbytes(n)
    return b"".join(sc + r[i:i + 32] for i in range(0, n, 32))


ts = [("token_embd.weight", [D, NV], 8, lambda: q8(D * NV, 0.05))]
for l in range(NL):
    p = "blk.%d." % l
    ts += [(p + "ssm_a", [1, NH], 0, lambda: f32(NH, -4.0, -0.3)), (p + "ssm_d", [1, NH], 0, lambda: f32(NH, 0.6, 1.2)),
           (p + "ssm_conv1d.bias", [DI + 2 * DS], 0, lambda: f32(DI + 2 * DS, -0.1, 0.1)),
           (p + "ssm_conv1d.weight", [4, DI + 2 * DS], 0, lambda: f32(4 * (DI + 2 * DS), -0.4, 0.4)),
           (p + "ssm_dt.bias", [NH], 0, lambda: f32(NH, -3.4, -2.2)),
           (p + "ssm_in.weight", [D, 2 * DI + 2 * DS + NH], 8, lambda: q8(D * (2 * DI + 2 * DS + NH), 0.04)),
           (p + "ssm_norm.weight", [DI, 1], 0, lambda: f32(DI, 0.5, 1.5)),
           (p + "ssm_out.weight", [DI, D], 8, lambda: q8(DI * D, 0.03)),
           (p + "attn_norm.weight", [D], 0, lambda: f32(D, 0.5, 1.5))]
ts.append(("output_norm.weight", [D], 0, lambda: f32(D, 0.5, 1.5)))
off, info = 0, b""
for n, sh, t, _ in ts:
    e = 1
    for x in sh:
        e *= x
    info += S(n) + struct.pack("<I", len(sh)) + struct.pack("<%dQ" % len(sh), *sh) + struct.pack("<IQ", t, off)
    size = e * 4 if t == 0 else e // 32 * 34
    off += (size + 31) // 32 * 32
with open(sys.argv[1], "wb") as f:
    f.write(b"GGUF" + struct.pack("<IQQ", 3, len(ts), len(kvs)) + b"".join(kvs) + info)
    f.write(b"\0" * (-f.tell() % 32))
    for _, _, _, make in ts:
        f.write(make())
        f.write(b"\0" * (-f.tell() % 32))
