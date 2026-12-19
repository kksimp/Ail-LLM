"""Convert a PyTorch state dict (pytorch_model.bin) to a safetensors file, once,
for ail-llm commands that read safetensors in place (e.g. `ail-llm clap`).

    python3 tools/pt_to_safetensors.py MODEL_DIR/pytorch_model.bin MODEL_DIR/model.safetensors

Floating-point tensors are kept as they are (dtype and shape); integer buffers
(position ids, index tables, counters) are left out. Needs only torch."""
import json, struct, sys
import torch


def main():
    src, dst = sys.argv[1], sys.argv[2]
    sd = torch.load(src, map_location="cpu", weights_only=True)
    names = {torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16", torch.float64: "F64"}
    header, blobs, off = {}, [], 0
    for k in sorted(sd):
        t = sd[k]
        if t.dtype not in names:
            continue
        t = t.contiguous()
        b = t.view(torch.uint8).numpy().tobytes() if t.dim() > 0 else t.reshape(1).view(torch.uint8).numpy().tobytes()
        header[k] = {"dtype": names[t.dtype], "shape": list(t.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with open(dst, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)
    print(f"{dst}: {len(header)} tensors, {off} bytes")


main()
