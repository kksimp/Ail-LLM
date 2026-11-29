"""Makes an 8-bit MLX model from a 4-bit one, for testing ail-llm's 8-bit kernels.

Every quantized tensor (a U32 `weight` with `scales` and `biases`) is dequantized
to bf16 as `mlx.core.dequantize` does, standing in for the original bf16 weights,
and quantized again to MLX affine 8-bit with the source's group size, the way MLX's
`quantize` does it; every other tensor is copied as it is. The output directory
gets `model.safetensors`, `config.json` with bits 8, and copies of the other
files (tokenizer, generation config). The source is never written to.

    python3 tools/make_8bit.py SRC_DIR DST_DIR

MLX affine quantization per group of `group` weights, in float32:
  scale = max((max - min) / 255, 1e-7)
  the extreme with the larger magnitude is the `edge` (min when |min| > |max|,
  and the scale is then positive; else max, with the scale negated), so
  q0 = round(edge / scale); when q0 != 0: scale = edge / q0 and bias = edge,
  else bias = 0. This makes 0 exactly representable.
  q = clip(round((w - bias) / scale), 0, 255), with the float32 scale and bias
  scale and bias are then stored as bf16 (round to nearest even), and
  w ~ q * scale + bias. Four q per U32 word, low byte first.
Both steps were checked bit for bit against `mlx.core.dequantize` and
`mlx.core.quantize` (MLX 0.32, CPU) on several layers.
"""

import json
import os
import shutil
import struct
import sys

import numpy as np

BITS = 8


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    return n, header


def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(x):
    """Rounds float32 to bf16 bits, to nearest even (NaN is not expected here)."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    return ((u + 0x7FFF + lsb) >> 16).astype(np.uint16)


def bf16_round(x):
    return bf16_to_f32(f32_to_bf16(x))


def f16_to_f32(u16):
    return u16.view(np.float16).astype(np.float32)


def f32_to_f16(x):
    return np.ascontiguousarray(x, dtype=np.float32).astype(np.float16).view(np.uint16)


def f16_round(x):
    return f16_to_f32(f32_to_f16(x))


# The file's 16-bit float type (BF16 or F16): decode, encode, round.
HALF = {"BF16": (bf16_to_f32, f32_to_bf16, bf16_round), "F16": (f16_to_f32, f32_to_f16, f16_round)}


def dequant(w, scales, biases, bits, group, half="BF16"):
    """The bf16 (or f16) weights of a quantized tensor, as float32, the way MLX's `dequantize`
    computes them in that type: `q * scale` and then `+ bias` are each rounded to it."""
    to_f32, _, rnd = HALF[half]
    per = 32 // bits
    mask = (1 << bits) - 1
    rows = w.shape[0]
    q = np.empty((rows, w.shape[1] * per), dtype=np.float32)
    for j in range(per):
        q[:, j::per] = ((w >> np.uint32(bits * j)) & np.uint32(mask)).astype(np.float32)
    q = q.reshape(rows, -1, group)
    out = rnd(rnd(q * to_f32(scales)[:, :, None]) + to_f32(biases)[:, :, None])
    return out.reshape(rows, -1)


def quantize(w, bits, group, half="BF16"):
    """MLX affine quantization of float32 `w` (rows x cols): packed U32, bf16 scales and biases."""
    n_bins = np.float32((1 << bits) - 1)
    rows = w.shape[0]
    g = w.reshape(rows, -1, group)
    w_max = g.max(axis=-1)
    w_min = g.min(axis=-1)
    side = np.abs(w_min) > np.abs(w_max)
    scale = np.maximum((w_max - w_min) / n_bins, np.float32(1e-7))
    scale = np.where(side, scale, -scale).astype(np.float32)
    edge = np.where(side, w_min, w_max).astype(np.float32)
    q0 = np.rint(edge / scale)
    at_zero = q0 == 0
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(at_zero, scale, edge / q0).astype(np.float32)
    bias = np.where(at_zero, np.float32(0), edge).astype(np.float32)
    q = np.rint((g - bias[:, :, None]) / scale[:, :, None])
    q = np.clip(q, 0, n_bins).astype(np.uint32).reshape(rows, -1)
    per = 32 // bits
    packed = np.zeros((rows, q.shape[1] // per), dtype=np.uint32)
    for j in range(per):
        packed |= q[:, j::per] << np.uint32(bits * j)
    enc = HALF[half][1]
    return packed, enc(scale), enc(bias)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    cfg = json.load(open(f"{src}/config.json"))
    qc = cfg["quantization"]
    bits, group = qc["bits"], qc["group_size"]
    os.makedirs(dst, exist_ok=True)
    n, header = read_header(f"{src}/model.safetensors")
    data = np.memmap(f"{src}/model.safetensors", dtype=np.uint8, mode="r", offset=8 + n)

    def raw(name):
        a, b = header[name]["data_offsets"]
        return data[a:b]

    names = [k for k in header if k != "__metadata__"]
    quantized = {k[: -len(".scales")] for k in names if k.endswith(".scales")}

    # The output's tensors, in the source's order, with their new shapes.
    out_info = {}
    for name in names:
        info = header[name]
        prefix, _, leaf = name.rpartition(".")
        shape = list(info["shape"])
        if prefix in quantized and leaf == "weight":
            shape[1] = shape[1] * BITS // bits
        out_info[name] = (info["dtype"], shape)
    size = {"BF16": 2, "F16": 2, "U32": 4, "F32": 4}
    new_header = {"__metadata__": header.get("__metadata__", {"format": "mlx"})}
    at = 0
    for name in names:
        dtype, shape = out_info[name]
        nbytes = size[dtype] * int(np.prod(shape))
        new_header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + nbytes]}
        at += nbytes
    hb = json.dumps(new_header, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)

    done = {}
    with open(f"{dst}/model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for name in names:
            prefix, _, leaf = name.rpartition(".")
            if prefix in quantized and leaf in ("weight", "scales", "biases"):
                if prefix not in done:
                    w = raw(prefix + ".weight").view(np.uint32).reshape(header[prefix + ".weight"]["shape"])
                    s = raw(prefix + ".scales").view(np.uint16).reshape(header[prefix + ".scales"]["shape"])
                    b = raw(prefix + ".biases").view(np.uint16).reshape(header[prefix + ".biases"]["shape"])
                    half = header[prefix + ".scales"]["dtype"]
                    pw, ps, pb = quantize(dequant(w, s, b, bits, group, half), BITS, group, half)
                    done[prefix] = {"weight": pw, "scales": ps, "biases": pb}
                    print(f"{prefix} {list(pw.shape)}", flush=True)
                f.write(done[prefix].pop(leaf).tobytes())
            else:
                f.write(raw(name).tobytes())
        assert f.tell() == 8 + len(hb) + at

    for leaf in ("quantization", "quantization_config"):
        if leaf in cfg:
            cfg[leaf]["bits"] = BITS
    with open(f"{dst}/config.json", "w") as f:
        json.dump(cfg, f, indent=4)
    idx = f"{src}/model.safetensors.index.json"
    if os.path.exists(idx):
        ij = json.load(open(idx))
        ij.setdefault("metadata", {})["total_size"] = at
        with open(f"{dst}/model.safetensors.index.json", "w") as f:
            json.dump(ij, f, indent=4)
    for other in os.listdir(src):
        if other not in ("model.safetensors", "config.json", "model.safetensors.index.json"):
            shutil.copyfile(f"{src}/{other}", f"{dst}/{other}")


if __name__ == "__main__":
    main()
