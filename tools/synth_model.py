# A random MLX 4-bit model directory with the shapes of the 1.5B coder model (dim 1536, 28
# layers, 12 heads, 2 KV heads, ffn 8960, vocab 151936, group 64), for timing where the real
# model cannot be downloaded (the cloud container). Its output is noise: use it for speed and
# profiles only, never for `check`. Feed token ids, since its tokenizer is a stub:
#   python3 tools/synth_model.py DIR && ./run.sh DIR x --ids "1 2 3" -n 32 --quiet
import json, struct, sys, os, numpy as np
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
dim, L, H, KV, ffn, vocab, group, bits = 1536, 28, 12, 2, 8960, 151936, 64, 4
rng = np.random.default_rng(1)
def bf16(a):
    return (np.asarray(a, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)
tensors = []
def lin(name, rows, cols, bias=False, sd=0.02):
    w = rng.integers(0, 2**32, size=(rows, cols * bits // 32), dtype=np.uint32)
    g = cols // group
    s = np.full((rows, g), sd / 4.6, dtype=np.float32) * rng.uniform(0.7, 1.3, size=(rows, g)).astype(np.float32)
    b = -7.5 * s
    tensors.append((name + ".weight", "U32", w))
    tensors.append((name + ".scales", "BF16", bf16(s).reshape(rows, g)))
    tensors.append((name + ".biases", "BF16", bf16(b).reshape(rows, g)))
    if bias:
        tensors.append((name + ".bias", "BF16", bf16(rng.normal(0, 0.01, rows))))
hd = dim // H
for i in range(L):
    p = f"model.layers.{i}"
    lin(p + ".self_attn.q_proj", dim, dim, True)
    lin(p + ".self_attn.k_proj", KV * hd, dim, True)
    lin(p + ".self_attn.v_proj", KV * hd, dim, True)
    lin(p + ".self_attn.o_proj", dim, dim)
    lin(p + ".mlp.gate_proj", ffn, dim)
    lin(p + ".mlp.up_proj", ffn, dim)
    lin(p + ".mlp.down_proj", dim, ffn)
    tensors.append((p + ".input_layernorm.weight", "BF16", bf16(np.ones(dim))))
    tensors.append((p + ".post_attention_layernorm.weight", "BF16", bf16(np.ones(dim))))
lin("model.embed_tokens", vocab, dim)
tensors.append(("model.norm.weight", "BF16", bf16(np.ones(dim))))
hdr, off = {}, 0
for n, dt, a in tensors:
    hdr[n] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [off, off + a.nbytes]}
    off += a.nbytes
h = json.dumps(hdr).encode()
h += b" " * ((8 - len(h) % 8) % 8)
with open(out + "/model.safetensors", "wb") as f:
    f.write(struct.pack("<Q", len(h))); f.write(h)
    for n, dt, a in tensors: f.write(a.tobytes())
json.dump({"hidden_size": dim, "num_hidden_layers": L, "num_attention_heads": H, "num_key_value_heads": KV,
  "intermediate_size": ffn, "vocab_size": vocab, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0,
  "eos_token_id": 151645, "quantization": {"bits": bits, "group_size": group}, "tie_word_embeddings": True},
  open(out + "/config.json", "w"))
voc = {}
for b in range(256):
    voc[bytes([b]).decode("latin-1") if b >= 33 and b < 127 else chr(0x100 + b)] = b
json.dump({"model": {"type": "BPE", "vocab": voc, "merges": []}, "added_tokens": []}, open(out + "/tokenizer.json", "w"))
print("ok", off)
