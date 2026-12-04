#!/usr/bin/env python3
"""The NumPy reference (ref.py) on a GGUF file: every tensor dequantized to
float32 as the format defines it, then the same forward pass in float64.

    gguf_ref.py FILE.gguf "ID ID ..." [N]

The prompt is given as token ids (`ail-llm tokenize FILE.gguf PROMPT_FILE`);
the output has ref.py's lines. Formats: F32, F16, Q4_0, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K.
"""
import struct
import sys

import numpy as np

from ref import Model

SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K"}
BLOCK = {"F32": (1, 4), "F16": (1, 2), "Q4_0": (32, 18), "Q8_0": (32, 34), "Q4_K": (256, 144), "Q6_K": (256, 210),
         "Q2_K": (256, 84), "Q3_K": (256, 110), "Q5_K": (256, 176)}


def read_gguf(path):
    data = np.memmap(path, dtype=np.uint8, mode="r")
    at = [0]

    def take(fmt):
        n = struct.calcsize("<" + fmt)
        v = struct.unpack_from("<" + fmt, data, at[0])[0]
        at[0] += n
        return v

    def text():
        n = take("Q")
        s = bytes(data[at[0]:at[0] + n]).decode("utf-8", "replace")
        at[0] += n
        return s

    def value(t):
        if t == 8:
            return text()
        if t == 9:
            et, n = take("I"), take("Q")
            if et == 8:
                for _ in range(n):
                    at[0] += 8 + struct.unpack_from("<Q", data, at[0])[0]
                return None
            at[0] += n * struct.calcsize("<" + SCALAR[et])
            return None
        return take(SCALAR[t])

    if bytes(data[:4]) != b"GGUF":
        raise SystemExit("not a GGUF file")
    at[0] = 4
    take("I")
    n_tensors, n_meta = take("Q"), take("Q")
    meta = {}
    for _ in range(n_meta):
        key = text()
        meta[key] = value(take("I"))
    infos = []
    for _ in range(n_tensors):
        name = text()
        dims = [take("Q") for _ in range(take("I"))]
        infos.append((name, dims[::-1], take("I"), take("Q")))
    align = meta.get("general.alignment", 32)
    base = (at[0] + align - 1) // align * align
    tensors = {}
    for name, shape, ty, off in infos:
        if ty not in TYPES:
            raise SystemExit(f"{name}: GGUF tensor type {ty} is not in this reference")
        tensors[name] = (TYPES[ty], shape, base + off)
    return data, meta, tensors


def dequant_rows(data, info, r0, r1):
    """Rows r0 to r1 - 1 of a 2-D or 3-D tensor seen as a matrix of all its rows
    (a 3-D tensor of experts is n_expert * rows rows)."""
    kind, shape, off = info
    cols = shape[-1]
    per, size = BLOCK[kind]
    rowb = cols // per * size
    return dequant(data, (kind, [r1 - r0, cols], off + r0 * rowb))


def dequant(data, info):
    kind, shape, off = info
    n = int(np.prod(shape))
    per, size = BLOCK[kind]
    raw = np.asarray(data[off:off + n // per * size])
    if kind == "F32":
        return raw.view(np.float32).reshape(shape)
    if kind == "F16":
        return raw.view(np.float16).astype(np.float32).reshape(shape)
    b = raw.reshape(-1, size)
    if kind == "Q4_0":
        d = b[:, :2].copy().view(np.float16).astype(np.float32)
        q = np.concatenate([b[:, 2:] & 15, b[:, 2:] >> 4], axis=1).astype(np.float32) - 8.0
        return (q * d).reshape(shape)
    if kind == "Q8_0":
        d = b[:, :2].copy().view(np.float16).astype(np.float32)
        q = b[:, 2:].copy().view(np.int8).astype(np.float32)
        return (q * d).reshape(shape)
    if kind in ("Q4_K", "Q5_K"):
        # d, dmin, 12 bytes of 6-bit scales and minimums, then (Q5_K) 32 bytes
        # of fifth bits, then 128 bytes of nibbles.
        d = b[:, 0:2].copy().view(np.float16).astype(np.float64)
        dmin = b[:, 2:4].copy().view(np.float16).astype(np.float64)
        s = b[:, 4:16].astype(np.int64)
        sc = np.concatenate([s[:, 0:4] & 63, (s[:, 8:12] & 15) | ((s[:, 0:4] >> 6) << 4)], axis=1)
        mn = np.concatenate([s[:, 4:8] & 63, (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)], axis=1)
        qs = b[:, size - 128:].reshape(-1, 4, 32).astype(np.int64)
        q = np.stack([qs & 15, qs >> 4], axis=2).reshape(-1, 8, 32)
        if kind == "Q5_K":
            # Bit j of qh[l] is the fifth bit of weight l of sub-block j.
            qh = b[:, 16:48].astype(np.int64)
            q = q + 16 * np.stack([(qh >> j) & 1 for j in range(8)], axis=1)
        q = q.astype(np.float64)
        # One rounding to float32 of the exact value, as the usual f32 code gives.
        w = (d * sc)[:, :, None] * q - (dmin * mn)[:, :, None]
        return w.astype(np.float32).reshape(shape)
    if kind in ("Q2_K", "Q3_K"):
        # Weight k = 128n + 32j + l is bits 2j, 2j + 1 of qs[32n + l]; scale k // 16.
        qoff = 16 if kind == "Q2_K" else 32
        qs = b[:, qoff:qoff + 64].astype(np.int64).reshape(-1, 2, 1, 32)
        q = ((qs >> (2 * np.arange(4)).reshape(1, 1, 4, 1)) & 3).reshape(-1, 256)
        if kind == "Q2_K":
            # 16 bytes: a 4-bit scale low, a 4-bit minimum high; qs; d; dmin.
            s = b[:, :16].astype(np.int64)
            d = b[:, 80:82].copy().view(np.float16).astype(np.float64)
            dmin = b[:, 82:84].copy().view(np.float16).astype(np.float64)
            w = np.repeat(d * (s & 15), 16, axis=1) * q - np.repeat(dmin * (s >> 4), 16, axis=1)
        else:
            # hmask 32, qs 64, 12 bytes of 6-bit scales, d. A weight is q - 4
            # where bit 4n + j of hmask[l] is clear.
            hm = b[:, :32].astype(np.int64).reshape(-1, 1, 1, 32)
            bit = (4 * np.arange(2).reshape(1, 2, 1, 1) + np.arange(4).reshape(1, 1, 4, 1))
            q = q - 4 * (1 - ((hm >> bit) & 1)).reshape(-1, 256)
            s = b[:, 96:108].astype(np.int64)
            i = np.arange(16)
            sc = (((s[:, i % 8] >> (4 * (i // 8))) & 15) | (((s[:, 8 + i % 4] >> (2 * (i // 4))) & 3) << 4)) - 32
            d = b[:, 108:110].copy().view(np.float16).astype(np.float64)
            w = np.repeat(d * sc, 16, axis=1) * q
        return w.astype(np.float32).reshape(shape)
    # Q6_K: 128 bytes of low nibbles, 64 of high 2-bit pairs, 16 i8 scales, d.
    ql, qh = b[:, :128], b[:, 128:192]
    sc = b[:, 192:208].copy().view(np.int8).astype(np.float32)
    d = b[:, 208:210].copy().view(np.float16).astype(np.float32)
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    for half in range(2):
        l4 = ql[:, 64 * half:64 * half + 64]
        h2 = qh[:, 32 * half:32 * half + 32]
        parts = [
            (l4[:, :32] & 15) | ((h2 & 3) << 4),
            (l4[:, 32:] & 15) | (((h2 >> 2) & 3) << 4),
            (l4[:, :32] >> 4) | (((h2 >> 4) & 3) << 4),
            (l4[:, 32:] >> 4) | (((h2 >> 6) & 3) << 4),
        ]
        for j, part in enumerate(parts):
            q = part.astype(np.float32) - 32.0
            for sub in range(2):
                s = d[:, 0] * sc[:, 8 * half + 2 * j + sub]
                lo = 128 * half + 32 * j + 16 * sub
                out[:, lo:lo + 16] = s[:, None] * q[:, 16 * sub:16 * sub + 16]
    return out.reshape(shape)


def get_opt(data, t, name):
    return dequant(data, t[name]).astype(np.float64) if name in t else None


ROPE_NORM = {"llama", "granitemoe", "granitemoeshared", "mistral3", "granite", "smollm3", "arcee", "internlm2", "minicpm", "xverse", "baichuan",
             "olmo", "plm", "ernie4_5", "deci", "command-r", "cohere2", "chatglm"}
SWA_PATTERN = {"gemma2": 2, "gemma3": 6, "olmo2": 4, "exaone4": 4}


class GModel(Model):
    """The decoder as llama.cpp's graphs for these architectures compute it, in float64:
    llama/qwen2/qwen3/gemma2/gemma3 (RMSNorm, GQA, rotary, gated MLP, optional q/k norms,
    post norms, sliding windows and soft caps)."""

    def __init__(self, path):
        data, meta, t = read_gguf(path)
        arch = meta["general.architecture"]
        g = lambda k, d=None: meta.get(f"{arch}.{k}", d)
        eos = [meta.get(k, -1) for k in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"]]
        self.cfg = {"eos_token_id": eos}
        self.n_layers = g("block_count")
        self.n_heads = g("attention.head_count")
        self.n_kv = g("attention.head_count_kv", self.n_heads)
        self.dim = g("embedding_length")
        self.hd = g("attention.key_length", self.dim // self.n_heads)
        self.eps = g("attention.layer_norm_rms_epsilon", 1e-6)
        self.theta = g("rope.freq_base", 10000.0)
        gemma = arch in ("gemma2", "gemma3")
        self.rope_norm = arch in ROPE_NORM
        self.gelu = gemma
        self.emb_scale = float(np.sqrt(self.dim)) if gemma else g("embedding_scale", 1.0)
        scale = g("attention.scale", 0.0)
        if not scale and gemma:
            big = (arch == "gemma2" and self.n_layers == 46) or (arch == "gemma3" and self.n_layers == 62)
            scale = 1.0 / np.sqrt(self.dim / self.n_heads if big else self.hd)
        self.scale = scale or 1.0 / np.sqrt(self.hd)
        self.att_cap = g("attn_logit_softcapping", 50.0 if arch == "gemma2" else 0.0)
        self.fin_cap = g("final_logit_softcapping", 30.0 if arch == "gemma2" else 0.0)
        swa = g("attention.sliding_window", 4096 if arch == "gemma2" else 0) if arch in SWA_PATTERN else 0
        pat = g("attention.sliding_window_pattern", SWA_PATTERN.get(arch, 0))
        if isinstance(pat, list):
            self.swa = [swa if (i < len(pat) and pat[i]) else 0 for i in range(self.n_layers)]
        else:
            self.swa = [swa if (pat == 0 or i % pat < pat - 1) and pat != 1 else 0 for i in range(self.n_layers)]
        nz = lambda x: x or 1.0
        self.res_scale = nz(g("residual_scale", 1.0))
        self.logit_scale = nz(g("logit_scale", 1.0))
        if not gemma:
            self.emb_scale = nz(self.emb_scale)
        if arch == "smollm3":
            self.rope_on = [(i + 1) % 4 != 0 for i in range(self.n_layers)]
        elif arch == "exaone4" and swa:
            self.rope_on = [bool(w) for w in self.swa]
        else:
            self.rope_on = [True] * self.n_layers
        get = lambda name: dequant(data, t[name])
        opt = lambda name: get(name).astype(np.float64) if name in t else None
        self.n_rot = g("rope.dimension_count", self.hd)
        half = self.n_rot // 2
        ar = np.arange(half, dtype=np.float64) * 2.0 / self.n_rot
        self.inv = 1.0 / (self.theta ** ar)
        self.mscale = 1.0
        if "rope_freqs.weight" in t:
            self.inv = self.inv / get("rope_freqs.weight").astype(np.float64)
        elif "rope_factors_short.weight" in t:
            self.inv = self.inv / get("rope_factors_short.weight").astype(np.float64)
            self.mscale = g("rope.scaling.attn_factor", 1.0)
        else:
            factor = g("rope.scaling.factor", 0.0) or g("rope.scale_linear", 0.0)
            if factor and factor != 1.0:
                self.inv = self.inv / factor
        self.inv_swa = None
        if arch == "gemma3" or g("rope.freq_base_swa") is not None:
            self.inv_swa = 1.0 / (g("rope.freq_base_swa", 10000.0) ** ar)
        self.embed = get("token_embd.weight")
        self.head = get("output.weight") if "output.weight" in t else self.embed
        names = {"q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "o_proj": "attn_output",
                 "gate_proj": "ffn_gate", "up_proj": "ffn_up", "down_proj": "ffn_down"}
        self.layers = []
        nq, nk, ffn = self.n_heads * self.hd, self.n_kv * self.hd, g("feed_forward_length")
        for i in range(self.n_layers):
            L = {ours: get(f"blk.{i}.{theirs}.weight") for ours, theirs in names.items()
                 if f"blk.{i}.{theirs}.weight" in t}
            if f"blk.{i}.attn_qkv.weight" in t:
                w = get(f"blk.{i}.attn_qkv.weight")
                L["q_proj"], L["k_proj"], L["v_proj"] = w[:nq], w[nq:nq + nk], w[nq + nk:]
            if f"blk.{i}.ffn_gate_inp.weight" in t:
                L.pop("gate_proj", None)
                L.pop("up_proj", None)
            elif "gate_proj" not in L:
                L["gate_proj"], L["up_proj"] = L["up_proj"][:ffn], L["up_proj"][ffn:]
            for ours in ["q_proj", "k_proj", "v_proj", "o_proj"]:
                bias = f"blk.{i}.{names[ours]}.bias"
                L[ours + ".b"] = get(bias) if bias in t else 0.0
            L["ln1"] = opt(f"blk.{i}.attn_norm.weight")
            L["ln2"] = opt(f"blk.{i}.ffn_norm.weight")
            L["qn"] = opt(f"blk.{i}.attn_q_norm.weight")
            L["kn"] = opt(f"blk.{i}.attn_k_norm.weight")
            L["post1"] = opt(f"blk.{i}.post_attention_norm.weight")
            L["post2"] = opt(f"blk.{i}.post_ffw_norm.weight")
            L["moe"] = self.load_moe(arch, meta, t, data, i) if f"blk.{i}.ffn_gate_inp.weight" in t else None
            self.layers.append(L)
        self.norm = get("output_norm.weight")
        self.k = [[] for _ in range(self.n_layers)]
        self.v = [[] for _ in range(self.n_layers)]

    def load_moe(self, arch, meta, t, data, i):
        """llama.cpp's build_moe_ffn: the router, the experts' tensors (dequantized one
        expert at a time when picked), the shared expert."""
        g = lambda k, d=None: meta.get(f"{arch}.{k}", d)
        p = f"blk.{i}"
        n = g("expert_count")
        used = g("expert_used_count")
        if isinstance(used, list):
            used = used[i]
        fused = f"{p}.ffn_gate_up_exps.weight" in t
        gname = f"{p}.ffn_gate_up_exps.weight" if fused else f"{p}.ffn_gate_exps.weight"
        uname = f"{p}.ffn_gate_up_exps.weight" if fused else f"{p}.ffn_up_exps.weight"
        rows = t[gname][1][0] * t[gname][1][1]
        ffn = rows // (2 * n if fused else n)
        bias = lambda name: get_opt(data, t, name)
        gating = g("expert_gating_func", 0) or 1
        if arch == "openai-moe":
            gating = 3
        M = {
            "n": n, "used": used, "ffn": ffn, "data": data,
            "router": dequant(data, t[f"{p}.ffn_gate_inp.weight"]).astype(np.float64),
            "router_b": bias(f"{p}.ffn_gate_inp.bias"),
            "gate": t[gname], "up": t[uname], "down": t[f"{p}.ffn_down_exps.weight"],
            "gate_b": bias(f"{p}.ffn_gate_exps.bias"), "up_b": bias(f"{p}.ffn_up_exps.bias"),
            "down_b": bias(f"{p}.ffn_down_exps.bias"),
            "gstride": 2 * ffn if fused else ffn, "uoff": ffn if fused else 0,
            "gating": gating,
            "norm": arch in ("qwen3moe", "llama", "granitemoe", "granitemoeshared", "mistral3") or bool(g("expert_weights_norm", False)),
            "scale": g("expert_weights_scale", 0.0),
            "oai": arch == "openai-moe",
            "sel_b": bias(f"{p}.exp_probs_b.bias"),
            "sh": None, "sh_inp": bias(f"{p}.ffn_gate_inp_shexp.weight"),
        }
        # Dequantized experts kept for later tokens: about 3 GB of float32 over all layers.
        per = 3 * ffn * self.dim * 4
        M["cache_max"] = max(1, int(3e9 / (per * self.n_layers)))
        if f"{p}.ffn_down_shexp.weight" in t:
            M["sh"] = [dequant(data, t[f"{p}.ffn_{w}_shexp.weight"]).astype(np.float64) for w in ("gate", "up", "down")]
        return M

    def moe_fwd(self, M, h):
        data, dim = M["data"], self.dim
        lg = M["router"] @ h
        if M["router_b"] is not None:
            lg = lg + M["router_b"]
        if M["gating"] == 1:
            e = np.exp(lg - lg.max())
            probs = e / e.sum()
        elif M["gating"] == 2:
            probs = 1.0 / (1.0 + np.exp(-lg))
        else:
            probs = lg
        sel = probs + M["sel_b"] if M["sel_b"] is not None else probs
        ids = sorted(range(len(sel)), key=lambda e: (-sel[e], e))[:M["used"]]
        w = np.array([probs[e] for e in ids])
        if M["gating"] == 3:
            w = np.exp(w - w.max())
            w = w / w.sum()
        if M["norm"]:
            w = w / max(w.sum(), 6.103515625e-5)
        if M["scale"] and M["scale"] != 1.0:
            w = w * M["scale"]
        out = np.zeros(dim)
        ffn = M["ffn"]
        for j, e in enumerate(ids):
            r0 = e * M["gstride"]
            cache = M.setdefault("cache", {})
            if e not in cache:
                if len(cache) >= M["cache_max"]:
                    cache.pop(next(iter(cache)))
                cache[e] = (dequant_rows(data, M["gate"], r0, r0 + ffn),
                            dequant_rows(data, M["up"], r0 + M["uoff"], r0 + M["uoff"] + ffn),
                            dequant_rows(data, M["down"], e * dim, (e + 1) * dim))
            wg, wu, wd = cache[e]
            gt = wg @ h
            u = wu @ h
            if M["gate_b"] is not None:
                gt = gt + M["gate_b"][e]
            if M["up_b"] is not None:
                u = u + M["up_b"][e]
            if M["oai"]:
                xg = np.minimum(gt, 7.0)
                y = np.clip(u, -7.0, 7.0)
                a = xg / (1.0 + np.exp(-1.702 * xg)) * (y + 1.0)
            else:
                a = gt / (1.0 + np.exp(-gt)) * u
            y = wd @ a
            if M["down_b"] is not None:
                y = y + M["down_b"][e]
            out = out + y * w[j]
        if M["sh"] is not None:
            sg, su, sd = M["sh"]
            gt, u = sg @ h, su @ h
            y = sd @ (gt / (1.0 + np.exp(-gt)) * u)
            if M["sh_inp"] is not None:
                y = y / (1.0 + np.exp(-(M["sh_inp"] @ h)))
            out = out + y
        return out

    def rope_at(self, x, pos, inv):
        ang = pos * inv
        c, s = np.cos(ang) * self.mscale, np.sin(ang) * self.mscale
        nr = self.n_rot
        out = x.copy()
        if self.rope_norm:
            a, b = x[..., 0:nr:2], x[..., 1:nr:2]
            out[..., 0:nr:2] = a * c - b * s
            out[..., 1:nr:2] = b * c + a * s
            return out
        half = nr // 2
        a, b = x[..., :half], x[..., half:nr]
        out[..., :half] = a * c - b * s
        out[..., half:nr] = b * c + a * s
        return out

    def step(self, tok, pos):
        x = self.embed[tok].astype(np.float64) * self.emb_scale
        for i, L in enumerate(self.layers):
            h = self.rms(x, L["ln1"]) if L["ln1"] is not None else x
            q = L["q_proj"] @ h + L["q_proj.b"]
            k = L["k_proj"] @ h + L["k_proj.b"]
            v = (L["v_proj"] @ h + L["v_proj.b"]).reshape(self.n_kv, self.hd)
            for name, vec, nh in (("qn", "q", self.n_heads), ("kn", "k", self.n_kv)):
                w = L[name]
                cur = q if vec == "q" else k
                if w is not None and len(w) == nh * self.hd and nh > 1:
                    cur = self.rms(cur, w)
                cur = cur.reshape(nh, self.hd)
                if w is not None and len(w) == self.hd:
                    cur = np.stack([self.rms(r, w) for r in cur])
                if vec == "q":
                    q = cur
                else:
                    k = cur
            inv = self.inv_swa if (self.swa[i] and self.inv_swa is not None) else self.inv
            if self.rope_on[i]:
                q = self.rope_at(q, pos, inv)
                k = self.rope_at(k, pos, inv)
            self.k[i].append(k)
            self.v[i].append(v)
            K = np.stack(self.k[i])
            V = np.stack(self.v[i])
            start = max(0, pos + 1 - self.swa[i]) if self.swa[i] else 0
            rep = self.n_heads // self.n_kv
            out = np.empty((self.n_heads, self.hd))
            for hh in range(self.n_heads):
                kv = hh // rep
                sc = K[start:, kv, :] @ q[hh] * self.scale
                if self.att_cap:
                    sc = self.att_cap * np.tanh(sc / self.att_cap)
                sc = np.exp(sc - sc.max())
                sc /= sc.sum()
                out[hh] = sc @ V[start:, kv, :]
            o = L["o_proj"] @ out.reshape(-1) + L["o_proj.b"]
            if L["post1"] is not None:
                o = self.rms(o, L["post1"])
            x = x + o * self.res_scale
            h = self.rms(x, L["ln2"]) if L["ln2"] is not None else x
            if L["moe"] is not None:
                dn = self.moe_fwd(L["moe"], h)
                if L["post2"] is not None:
                    dn = self.rms(dn, L["post2"])
                x = x + dn * self.res_scale
                continue
            gt = L["gate_proj"] @ h
            u = L["up_proj"] @ h
            if self.gelu:
                a = 0.5 * gt * (1.0 + np.tanh(0.7978845608028654 * (gt + 0.044715 * gt ** 3))) * u
            else:
                a = gt / (1.0 + np.exp(-gt)) * u
            dn = L["down_proj"] @ a
            if L["post2"] is not None:
                dn = self.rms(dn, L["post2"])
            x = x + dn * self.res_scale
        x = self.rms(x, self.norm)
        y = self.head @ x / self.logit_scale
        if self.fin_cap:
            y = self.fin_cap * np.tanh(y / self.fin_cap)
        return y


def main():
    path, ids = sys.argv[1], [int(x) for x in sys.argv[2].split()]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    print("prompt_ids", " ".join(map(str, ids)))
    m = GModel(path)
    logits = None
    for pos, tok in enumerate(ids):
        logits = m.step(tok, pos)
    out = []
    pos = len(ids)
    for _ in range(n):
        nxt = int(np.argmax(logits))
        top = np.sort(logits)[-2:]
        print(f"tok {nxt} logit {logits[nxt]:.4f} margin {top[1] - top[0]:.4f}", flush=True)
        out.append(nxt)
        if nxt in m.cfg["eos_token_id"]:
            break
        logits = m.step(nxt, pos)
        pos += 1
    print("gen_ids", " ".join(map(str, out)))


if __name__ == "__main__":
    main()
