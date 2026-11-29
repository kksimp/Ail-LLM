#!/usr/bin/env python3
"""Measurement only: re-packs an MLX 4-bit model.safetensors for layout experiments.

    repack.py SRC_DIR DST_DIR order    the same tensors, in the order a pass reads them
    repack.py SRC_DIR DST_DIR blk      each matrix as blocks of B rows: the rows' weights,
                                       then their scales, then their biases (NAME.packed)

The result is a pure function of the source file. B is the number of rows one kernel call
takes in exact mode (1536 sums of 4 lanes), so a call's three streams are one stream.
"""
import json, os, struct, sys
import numpy as np

src, dst, mode = sys.argv[1:4]
f = open(os.path.join(src, "model.safetensors"), "rb")
n = struct.unpack("<Q", f.read(8))[0]
head = json.loads(f.read(n))
meta = head.pop("__metadata__", None)
data = np.memmap(os.path.join(src, "model.safetensors"), dtype=np.uint8, mode="r", offset=8 + n)
group = json.load(open(os.path.join(src, "config.json")))["quantization"]["group_size"]

def raw(name):
    a, b = head[name]["data_offsets"]
    return data[a:b]

def pass_key(name):
    order = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
             "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
    kind = {"weight": 0, "scales": 1, "biases": 2}
    p = name.split(".")
    if p[0] == "model" and p[1] == "layers" and ".".join(p[3:5]) in order and p[5] in kind:
        return (1, int(p[2]), order.index(".".join(p[3:5])), kind[p[5]])
    if p[-1] in kind and len(head[name]["shape"]) == 2:
        return (2, 0, 0, kind[p[-1]])
    return (0, 0, 0, 0)  # norms and layer biases: small, read at load

names = sorted(head, key=lambda k: (pass_key(k), k))
out_head, chunks, at = {}, [], 0

def put(name, dtype, shape, buf):
    global at
    out_head[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + len(buf)]}
    chunks.append(buf)
    at += len(buf)

done = set()
for name in names:
    if name in done:
        continue
    base = name.rsplit(".", 1)[0]
    if mode == "blk" and pass_key(name)[0] > 0:
        w, s, b = (head[base + "." + k] for k in ("weight", "scales", "biases"))
        rows, rb = w["shape"][0], w["shape"][1] * 4
        gpr = s["shape"][1]
        bb = max(1, 1536 // (4 * gpr))
        assert rows % bb == 0
        wr = np.asarray(raw(base + ".weight")).reshape(rows // bb, bb * rb)
        sr = np.asarray(raw(base + ".scales")).reshape(rows // bb, bb * gpr * 2)
        br = np.asarray(raw(base + ".biases")).reshape(rows // bb, bb * gpr * 2)
        put(base + ".packed", "U8", [rows, rb + 4 * gpr], np.concatenate([wr, sr, br], axis=1).reshape(-1))
        done.update(base + "." + k for k in ("weight", "scales", "biases"))
        # The dtype of the scales, for the loader.
        continue
    put(name, head[name]["dtype"], head[name]["shape"], raw(name))
    done.add(name)

if meta is not None:
    out_head["__metadata__"] = meta
text = json.dumps(out_head, separators=(",", ":")).encode()
text += b" " * (-(8 + len(text)) % 64)
os.makedirs(dst, exist_ok=True)
with open(os.path.join(dst, "model.safetensors"), "wb") as o:
    o.write(struct.pack("<Q", len(text)))
    o.write(text)
    for c in chunks:
        o.write(np.asarray(c).tobytes())
for extra in ("config.json", "tokenizer.json", "tokenizer_config.json"):
    p = os.path.join(dst, extra)
    if not os.path.exists(p):
        os.symlink(os.path.abspath(os.path.join(src, extra)), p)
print("wrote", os.path.join(dst, "model.safetensors"), 8 + len(text) + at, "bytes")
