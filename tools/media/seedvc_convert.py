#!/usr/bin/env python3
"""One-time converter for `ail-llm seedvc`: the voice converter's PyTorch checkpoints
(pickles, which AIL does not read) into one single-precision safetensors file.

    python3 tools/media/seedvc_convert.py OUT.safetensors \
        --dit DIT.pth --speaker SPEAKER.bin --vocoder GENERATOR.pt --pitch PITCH.pt

DIT.pth is the voice converter's f0-conditioned 44.1 kHz checkpoint (its `net` holds
`cfm` and `length_regulator`), SPEAKER.bin the speaker encoder's state dict, GENERATOR.pt
the 44.1 kHz vocoder's (`generator`), PITCH.pt the pitch tracker's. Names get the
prefixes dit., lr., spk., voc. and pitch.; PyTorch's `module.` prefix is dropped,
weight-norm pairs (`weight_g`, `weight_v`) become `weight` (g * v / |v| over every axis
but the first, as torch.nn.utils.remove_weight_norm), and integer buffers are left out.
Needs PyTorch only to read the pickles; nothing at run time.
"""
import argparse, json, struct, sys
import torch


def fold(sd):
    out = {}
    for k, v in sd.items():
        if k.startswith("module."):
            k = k[len("module."):]
        out[k] = v
    for k in [k for k in out if k.endswith(".weight_g")]:
        base = k[: -len("_g")]
        g, v = out.pop(k), out.pop(base + "_v")
        dims = tuple(range(1, v.dim()))
        out[base] = g * v / v.norm(dim=dims, keepdim=True)
    return {k: v for k, v in out.items() if v.is_floating_point()}


def write(path, tensors):
    header, blobs, off = {}, [], 0
    for k in sorted(tensors):
        b = tensors[k].detach().to(torch.float32).contiguous().numpy().tobytes()
        header[k] = {"dtype": "F32", "shape": list(tensors[k].shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--dit", required=True)
    ap.add_argument("--speaker", required=True)
    ap.add_argument("--vocoder", required=True)
    ap.add_argument("--pitch", required=True)
    a = ap.parse_args()
    load = lambda p: torch.load(p, map_location="cpu", weights_only=False)
    net = load(a.dit)["net"]
    parts = {
        "dit.": fold(net["cfm"]),
        "lr.": fold(net["length_regulator"]),
        "spk.": fold(load(a.speaker)),
        "voc.": fold(load(a.vocoder)["generator"]),
        "pitch.": fold(load(a.pitch)),
    }
    tensors = {p + k: v for p, sd in parts.items() for k, v in sd.items()}
    write(a.out, tensors)
    print(f"{a.out}: {len(tensors)} tensors, {sum(v.numel() for v in tensors.values()) / 1e6:.1f} M numbers")


if __name__ == "__main__":
    sys.exit(main())
