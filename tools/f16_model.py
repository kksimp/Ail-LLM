#!/usr/bin/env python3
# Copies an MLX model directory with every BF16 tensor turned into F16, for the f32 token's fused forms,
# which read half-precision scales only (`./run.sh replay`). Fails if a value does not fit a half exactly.
#   python3 tools/f16_model.py SRC_DIR DST_DIR
import json, os, shutil, struct, sys

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
for f in ("config.json", "tokenizer.json"):
    shutil.copy(os.path.join(src, f), os.path.join(dst, f))
d = open(os.path.join(src, "model.safetensors"), "rb").read()
n = struct.unpack("<Q", d[:8])[0]
hdr = json.loads(d[8:8 + n])
body = d[8 + n:]
parts, off, out = [], 0, {}
for name in sorted((k for k in hdr if k != "__metadata__"), key=lambda k: hdr[k]["data_offsets"][0]):
    t = hdr[name]
    a, b = t["data_offsets"]
    data, dt = body[a:b], t["dtype"]
    if dt == "BF16":
        vals = [struct.unpack("<f", struct.pack("<I", v << 16))[0] for (v,) in struct.iter_unpack("<H", data)]
        data = b"".join(struct.pack("<e", v) for v in vals)
        if any(struct.unpack("<e", struct.pack("<e", v))[0] != v for v in vals):
            sys.exit("%s: a value does not fit a half" % name)
        dt = "F16"
    out[name] = {"dtype": dt, "shape": t["shape"], "data_offsets": [off, off + len(data)]}
    parts.append(data)
    off += len(data)
h = json.dumps(out, sort_keys=True).encode()
h += b" " * ((8 - len(h) % 8) % 8)
with open(os.path.join(dst, "model.safetensors"), "wb") as f:
    f.write(struct.pack("<Q", len(h)))
    f.write(h)
    for p in parts:
        f.write(p)
