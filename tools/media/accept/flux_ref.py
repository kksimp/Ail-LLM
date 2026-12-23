# f32 reference of the 4-step image pipeline over the mflux 4-bit files (weights dequantised to f32).
# Usage: ref.py MODEL_DIR SIZE OUTDIR "prompt" [--latents FILE.npy] [--stages te,dit,vae]
# Dumps every stage as .npy in OUTDIR. Mirrors mflux's code path, in f32.
import sys, os, json, math, time, numpy as np, torch
from safetensors.torch import load_file
torch.set_grad_enabled(False)
md, size, out, prompt = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
args = sys.argv[5:]
os.makedirs(out, exist_ok=True)
lat_file = args[args.index('--latents') + 1] if '--latents' in args else None
stages = args[args.index('--stages') + 1].split(',') if '--stages' in args else ['te', 'dit', 'vae']

def load_dir(sub):
    w = {}
    for f in sorted(os.listdir(f"{md}/{sub}")):
        if f.endswith('.safetensors'):
            w.update(load_file(f"{md}/{sub}/{f}"))
    return w

def deq(w, p):
    q = w[p + '.weight']
    if q.dtype != torch.uint32 and q.dtype != torch.int32:
        return q.float()
    q = q.view(torch.int32)
    rows, cw = q.shape
    sh = torch.arange(0, 32, 4, dtype=torch.int32)
    n = ((q.unsqueeze(-1) >> sh) & 15).reshape(rows, cw * 8).float()
    s = w[p + '.scales'].float(); b = w[p + '.biases'].float()
    g = n.shape[1] // s.shape[1]
    return (n.reshape(rows, -1, g) * s.unsqueeze(-1) + b.unsqueeze(-1)).reshape(rows, -1)

def lin(w, p, x):
    y = x @ deq(w, p).T
    if p + '.bias' in w:
        y = y + w[p + '.bias'].float()
    return y

def rms(x, wt, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * wt.float()

def ln(x, eps=1e-6):
    m = x.mean(-1, keepdim=True); v = (x - m).pow(2).mean(-1, keepdim=True)
    return (x - m) * torch.rsqrt(v + eps)

T0 = time.time()
# ---------------- text encoder ----------------
if 'te' in stages:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(f"{md}/tokenizer")
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    enc = tok([text], padding="max_length", max_length=512, truncation=True, return_tensors="pt")
    ids = enc.input_ids[0]; mask = enc.attention_mask[0]
    np.save(f"{out}/ids.npy", ids.numpy().astype(np.int32))
    np.save(f"{out}/mask.npy", mask.numpy().astype(np.int32))
    print("text:", repr(text), "tokens", int(mask.sum()), flush=True)
    w = load_dir("text_encoder")
    T = ids.shape[0]
    x = deq(w, "embed_tokens")[ids]
    nh, nkv, hd = 32, 8, 128
    inv = 1.0 / (1e6 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    fr = torch.arange(T, dtype=torch.float32)[:, None] * inv[None, :]
    emb = torch.cat([fr, fr], -1); cos, sin = emb.cos(), emb.sin()
    def rot(v):
        h = v.shape[-1] // 2
        return torch.cat([-v[..., h:], v[..., :h]], -1)
    causal = torch.triu(torch.full((T, T), float('-inf')), 1)
    am = causal + torch.where(mask[None, :] == 1, 0.0, float('-inf'))
    hs = [x]
    for i in range(27):
        p = f"layers.{i}"
        h = rms(x, w[p + '.input_layernorm.weight'], 1e-6)
        q = lin(w, p + '.self_attn.q_proj', h).view(T, nh, hd)
        k = lin(w, p + '.self_attn.k_proj', h).view(T, nkv, hd)
        v = lin(w, p + '.self_attn.v_proj', h).view(T, nkv, hd)
        q = rms(q, w[p + '.self_attn.q_norm.weight'], 1e-6).transpose(0, 1)
        k = rms(k, w[p + '.self_attn.k_norm.weight'], 1e-6).transpose(0, 1)
        q = q * cos + rot(q) * sin; k = k * cos + rot(k) * sin
        k = k.repeat_interleave(nh // nkv, 0); vv = v.transpose(0, 1).repeat_interleave(nh // nkv, 0)
        a = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(hd) + am, -1) @ vv
        x = x + lin(w, p + '.self_attn.o_proj', a.transpose(0, 1).reshape(T, nh * hd))
        h = rms(x, w[p + '.post_attention_layernorm.weight'], 1e-6)
        g = lin(w, p + '.mlp.gate_proj', h); u = lin(w, p + '.mlp.up_proj', h)
        x = x + lin(w, p + '.mlp.down_proj', torch.nn.functional.silu(g) * u)
        hs.append(x)
        if i in (8, 17, 26):
            np.save(f"{out}/te_h{i+1}.npy", x.numpy())
    pe = torch.cat([hs[9], hs[18], hs[27]], -1)
    np.save(f"{out}/prompt_embeds.npy", pe.numpy())
    del w
    print("te s", time.time() - T0, flush=True)
else:
    pe = torch.from_numpy(np.load(f"{out}/prompt_embeds.npy"))

# ---------------- schedule ----------------
lh = lw = size // 16
seq = lh * lw
def emp_mu(n, steps):
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666
    if n > 4300:
        return a2 * n + b2
    m200 = a2 * n + b2; m10 = a1 * n + b1
    a = (m200 - m10) / 190.0; b = m200 - 200.0 * a
    return a * steps + b
steps = 4
mu = emp_mu(seq, steps)
sig = np.linspace(1.0, 1.0 / steps, steps, dtype=np.float32)
sig = (np.exp(np.float32(mu)) / (np.exp(np.float32(mu)) + (1.0 / sig - 1.0))).astype(np.float32)
sigmas = np.concatenate([sig, [0.0]]).astype(np.float32)
np.save(f"{out}/sigmas.npy", sigmas)
print("sigmas", sigmas, flush=True)

# ---------------- DiT ----------------
if 'dit' in stages:
    if lat_file:
        lat = torch.from_numpy(np.load(lat_file)).float().reshape(128, seq).T.contiguous()
    else:
        lat = torch.from_numpy(np.load(f"{out}/noise.npy")).float().reshape(128, seq).T.contiguous()
    w = load_dir("transformer")
    D, H, HD = 3072, 24, 128
    def rope_tab(ids):
        cs, sn = [], []
        for i in range(4):
            sc = torch.arange(0, 32, 2, dtype=torch.float32) / 32
            om = 1.0 / (2000.0 ** sc)
            o = ids[:, i:i+1].float() * om[None, :]
            cs.append(o.cos()); sn.append(o.sin())
        return torch.cat(cs, -1), torch.cat(sn, -1)
    tid = torch.zeros(512, 4); tid[:, 3] = torch.arange(512)
    hh, ww = torch.meshgrid(torch.arange(lh), torch.arange(lw), indexing='ij')
    iid = torch.zeros(seq, 4); iid[:, 1] = hh.reshape(-1); iid[:, 2] = ww.reshape(-1)
    c1, s1 = rope_tab(tid); c2, s2 = rope_tab(iid)
    cos = torch.cat([c1, c2]); sin = torch.cat([s1, s2])
    def rope(x):  # x [H, S, 128], interleaved pairs
        x2 = x.reshape(*x.shape[:-1], -1, 2); re, im = x2[..., 0], x2[..., 1]
        return torch.stack([re * cos - im * sin, im * cos + re * sin], -1).reshape(x.shape)
    def heads(x):
        return x.view(x.shape[0], H, HD).transpose(0, 1)
    def attn(q, k, v):
        a = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(HD), -1) @ v
        return a.transpose(0, 1).reshape(-1, D)
    def swiglu(x):
        a, b = x.chunk(2, -1); return torch.nn.functional.silu(a) * b
    def temb_of(t):
        half = 128
        fr = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
        a = t * fr
        e = torch.cat([a.cos(), a.sin()])  # flip_sin_to_cos
        return lin(w, 'time_guidance_embed.linear_2', torch.nn.functional.silu(lin(w, 'time_guidance_embed.linear_1', e[None])))[0]
    ctx0 = lin(w, 'context_embedder', pe)
    for st in range(steps):
        t = float(sigmas[st] * 1000.0)
        temb = temb_of(torch.tensor(t, dtype=torch.float32))
        st_ = torch.nn.functional.silu(temb)[None]
        mi = lin(w, 'double_stream_modulation_img.linear', st_)[0].chunk(6)
        mt = lin(w, 'double_stream_modulation_txt.linear', st_)[0].chunk(6)
        ms = lin(w, 'single_stream_modulation.linear', st_)[0].chunk(3)
        x = lin(w, 'x_embedder', lat); c = ctx0.clone()
        for b in range(5):
            p = f'transformer_blocks.{b}.'
            nx = (1 + mi[1]) * ln(x) + mi[0]; nc = (1 + mt[1]) * ln(c) + mt[0]
            q = rms(heads(lin(w, p + 'attn.to_q', nx)), w[p + 'attn.norm_q.weight'], 1e-5)
            k = rms(heads(lin(w, p + 'attn.to_k', nx)), w[p + 'attn.norm_k.weight'], 1e-5)
            v = heads(lin(w, p + 'attn.to_v', nx))
            cq = rms(heads(lin(w, p + 'attn.add_q_proj', nc)), w[p + 'attn.norm_added_q.weight'], 1e-5)
            ck = rms(heads(lin(w, p + 'attn.add_k_proj', nc)), w[p + 'attn.norm_added_k.weight'], 1e-5)
            cv = heads(lin(w, p + 'attn.add_v_proj', nc))
            Q = rope(torch.cat([cq, q], 1)); K = rope(torch.cat([ck, k], 1)); V = torch.cat([cv, v], 1)
            a = attn(Q, K, V)
            x = x + mi[2] * lin(w, p + 'attn.to_out', a[512:])
            c = c + mt[2] * lin(w, p + 'attn.to_add_out', a[:512])
            x = x + mi[5] * lin(w, p + 'ff.linear_out', swiglu(lin(w, p + 'ff.linear_in', (1 + mi[4]) * ln(x) + mi[3])))
            c = c + mt[5] * lin(w, p + 'ff_context.linear_out', swiglu(lin(w, p + 'ff_context.linear_in', (1 + mt[4]) * ln(c) + mt[3])))
        hcat = torch.cat([c, x])
        for b in range(20):
            p = f'single_transformer_blocks.{b}.attn.'
            n = (1 + ms[1]) * ln(hcat) + ms[0]
            pr = lin(w, p + 'to_qkv_mlp_proj', n)
            q, k, v = pr[:, :D], pr[:, D:2*D], pr[:, 2*D:3*D]
            q = rope(rms(heads(q), w[p + 'norm_q.weight'], 1e-5)); k = rope(rms(heads(k), w[p + 'norm_k.weight'], 1e-5))
            a = attn(q, k, heads(v))
            hcat = hcat + ms[2] * lin(w, p + 'to_out', torch.cat([a, swiglu(pr[:, 3*D:])], -1))
        x = hcat[512:]
        e = lin(w, 'norm_out.linear', torch.nn.functional.silu(temb)[None])[0]
        sc, shf = e[:D], e[D:]
        x = ln(x) * (1 + sc) + shf
        noise = lin(w, 'proj_out', x)
        np.save(f"{out}/v{st}.npy", noise.numpy())
        lat = lat + (float(sigmas[st + 1]) - float(sigmas[st])) * noise
        np.save(f"{out}/lat{st}.npy", lat.numpy())
        print("step", st, time.time() - T0, flush=True)
    del w
elif 'vae' in stages:
    lat = torch.from_numpy(np.load(f"{out}/lat{steps-1}.npy"))

# ---------------- VAE decode ----------------
if 'vae' in stages:
    w = load_dir("vae")
    def conv(x, p, pad=1):  # x [C, H, W]; mlx weight [O, kh, kw, I]
        wt = w[p + '.weight'].float().permute(0, 3, 1, 2)
        return torch.nn.functional.conv2d(x[None], wt, w[p + '.bias'].float(), padding=pad)[0]
    def gn(x, p, eps=1e-6):
        return torch.nn.functional.group_norm(x[None], 32, w[p + '.weight'].float(), w[p + '.bias'].float(), eps)[0]
    def res(x, p):
        h = conv(torch.nn.functional.silu(gn(x, p + '.norm1')), p + '.conv1')
        h = conv(torch.nn.functional.silu(gn(h, p + '.norm2')), p + '.conv2')
        if p + '.conv_shortcut.weight' in w:
            x = conv(x, p + '.conv_shortcut', 0)
        return x + h
    z = lat.T.reshape(128, lh, lw)
    bm = w['bn.running_mean'].float(); bv = w['bn.running_var'].float()
    z = z * torch.sqrt(bv + 1e-4)[:, None, None] + bm[:, None, None]
    z = z.reshape(32, 2, 2, lh, lw).permute(0, 3, 1, 4, 2).reshape(32, lh * 2, lw * 2)
    np.save(f"{out}/vae_in.npy", z.numpy())
    z = conv(z, 'post_quant_conv', 0)
    h = conv(z, 'decoder.conv_in')
    h = res(h, 'decoder.mid_block.resnets.0')
    C, HH, WW = h.shape
    p = 'decoder.mid_block.attentions.0'
    n = gn(h, p + '.group_norm').reshape(C, -1).T
    q = lin(w, p + '.to_q', n); k = lin(w, p + '.to_k', n); v = lin(w, p + '.to_v', n)
    a = torch.softmax(q @ k.T / math.sqrt(C), -1) @ v
    h = h + lin(w, p + '.to_out', a).T.reshape(C, HH, WW)
    h = res(h, 'decoder.mid_block.resnets.1')
    np.save(f"{out}/vae_mid.npy", h.numpy())
    for i in range(4):
        for j in range(3):
            h = res(h, f'decoder.up_blocks.{i}.resnets.{j}')
        if f'decoder.up_blocks.{i}.upsamplers.0.conv.weight' in w:
            h = h.repeat_interleave(2, 1).repeat_interleave(2, 2)
            h = conv(h, f'decoder.up_blocks.{i}.upsamplers.0.conv')
    h = conv(torch.nn.functional.silu(gn(h, 'decoder.conv_norm_out')), 'decoder.conv_out')
    np.save(f"{out}/image.npy", h.numpy())
    from PIL import Image
    im = ((h.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()  # mflux: (x/2+0.5).clip(0,1)*255
    Image.fromarray(im).save(f"{out}/ref.png")
    print("vae s", time.time() - T0, flush=True)
