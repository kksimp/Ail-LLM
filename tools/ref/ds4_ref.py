"""DeepSeek V4 (deepseek4) in float64, as llama.cpp's graph computes it (src/models/deepseek4.cpp,
DeepSeek's inference/model.py). The reference for src/llm/ds4.ail.

The hidden state is `hyper_connection.count` streams, mixed as GLM-5.3-Flash's (g5n_ref.py); the
output norm reads the streams weighted by `sigmoid(output_hc_fn . rms(streams) * scale + base) + eps`.

Attention is one key/value head of `key_length` (the key is the value): the query
`attn_q_b(rms(attn_q_a x) q_a_norm)` RMS-normed a head (no weight), the key
`rms(attn_kv x) kv_a_norm`, both turned in pairs on their last `rope.dimension_count` features.
Every head attends, with its sink logit, over the last `sliding_window` keys and, on a layer whose
`attention.compress_ratios` entry r is not 0, over compressed keys: block j of r positions is,
feature by feature, the softmax over its members of `attn_compressor_gate x + ape[member]` times
their `attn_compressor_kv x`, RMS-normed by `attn_compressor_norm` and turned at position j r. For
r = 4 a block also reads the block before (the first half of the compressor's `2 key_length`
outputs and ape columns; the block's own the second half). A block counts once complete. r = 128
layers read every complete block; r = 4 layers the `attention.indexer.top_k` blocks the indexer
scores best: `sum_h relu(iq_h . ik_j) iw_h`, `iq = indexer.attn_q_b` of the q latent turned at
the position, `iw = indexer.proj x / sqrt(heads * key_length)`, the keys `ik` the indexer
compressor's blocks (as above, its own weights). Compressed layers turn by
`compress_rope_freq_base` with YaRN (its magnitude cancelled), the others by `rope.freq_base`
plain. The output is turned back at the position, split into `output_group_count` groups each
through its rows of `attn_output_a`, then `attn_output_b`.

Experts: `sqrt(softplus(logits))` probabilities; the first `hash_layer_count` layers take the
token's experts from `ffn_gate_tid2eid`, the rest the best of probabilities plus `exp_probs_b`;
the weights are the probabilities, normed and scaled; a shared expert. Every SwiGLU limit clamps
the gate before the SiLU."""
import numpy as np

from gguf_ref import dequant, dequant_rows, read_gguf, stop_ids


def f16(x):
    return np.asarray(x, dtype=np.float64).astype(np.float16).astype(np.float64)


class Ds4Model:
    def __init__(self, path, kv16=False):
        from gguf_ref import GModel
        data, meta, t = read_gguf(path)
        self.data, self.t = data, t
        arch = meta["general.architecture"]
        g = lambda k, d=None: meta.get(f"{arch}.{k}", d)
        get = lambda name: GModel.cached(path, data, t[name]).astype(np.float64)
        vec = lambda name: dequant(data, t[name]).astype(np.float64).reshape(-1)
        self.kv16 = kv16
        self.n_layers = g("block_count") - g("nextn_predict_layers", 0)
        self.dim, self.nh = g("embedding_length"), g("attention.head_count")
        self.hd = g("attention.key_length")
        self.eps = g("attention.layer_norm_rms_epsilon")
        self.rd = g("rope.dimension_count")
        self.win = g("attention.sliding_window")
        self.ratios = g("attention.compress_ratios")
        self.groups, self.orank = g("attention.output_group_count"), g("attention.output_lora_rank")
        self.nih, self.ihd = g("attention.indexer.head_count"), g("attention.indexer.key_length")
        self.top = g("attention.indexer.top_k")
        self.hc, self.iters = g("hyper_connection.count"), g("hyper_connection.sinkhorn_iterations")
        self.heps = float(g("hyper_connection.epsilon"))
        self.nhash = g("hash_layer_count", 0)
        self.used = g("expert_used_count")
        self.norm_w = bool(g("expert_weights_norm", False))
        self.scale = g("expert_weights_scale", 0.0)
        lim = lambda k, i: (lambda v: v[i] if isinstance(v, list) else v)(g(k, 0.0))
        half = np.arange(self.rd // 2, dtype=np.float64)
        self.inv_main = g("rope.freq_base", 10000.0) ** (-half * 2.0 / self.rd)
        cb = g("attention.compress_rope_freq_base")
        inv_c = cb ** (-half * 2.0 / self.rd)
        factor = g("rope.scaling.factor", 0.0)
        if g("rope.scaling.type") == "yarn" and factor and factor != 1.0:
            n_orig = g("rope.scaling.original_context_length", g("context_length"))
            corr = lambda beta: self.rd * np.log(n_orig / (beta * 2 * np.pi)) / (2 * np.log(cb))
            lo = max(0.0, np.floor(corr(g("rope.scaling.yarn_beta_fast", 32.0))))
            hi = min(self.rd - 1.0, np.ceil(corr(g("rope.scaling.yarn_beta_slow", 1.0))))
            ramp = 1.0 - np.clip((half - lo) / max(0.001, hi - lo), 0.0, 1.0)
            inv_c = inv_c * ((1.0 / factor) * (1.0 - ramp) + ramp)
        self.inv_comp = inv_c
        self.L = []
        for i in range(self.n_layers):
            p = f"blk.{i}"
            r = self.ratios[i]
            L = {"an": vec(f"{p}.attn_norm.weight"), "fn": vec(f"{p}.ffn_norm.weight"),
                 "hca": (get(f"{p}.hc_attn_fn.weight"), vec(f"{p}.hc_attn_base.weight"), vec(f"{p}.hc_attn_scale.weight")),
                 "hcf": (get(f"{p}.hc_ffn_fn.weight"), vec(f"{p}.hc_ffn_base.weight"), vec(f"{p}.hc_ffn_scale.weight")),
                 "sinks": vec(f"{p}.attn_sinks.weight"),
                 "qa": get(f"{p}.attn_q_a.weight"), "qan": vec(f"{p}.attn_q_a_norm.weight"),
                 "qb": get(f"{p}.attn_q_b.weight"),
                 "kv": get(f"{p}.attn_kv.weight"), "kvn": vec(f"{p}.attn_kv_a_norm.weight"),
                 "oa": get(f"{p}.attn_output_a.weight"), "ob": get(f"{p}.attn_output_b.weight"),
                 "r": r, "inv": self.inv_comp if r else self.inv_main,
                 "raw": [], "lim_e": lim("swiglu_clamp_exp", i), "lim_s": lim("swiglu_clamp_shexp", i)}
            if r:
                L["comp"] = self.compressor(get, vec, f"{p}.attn_compressor", r, self.hd)
            if r == 4:
                L["iqb"], L["ip"] = get(f"{p}.indexer.attn_q_b.weight"), get(f"{p}.indexer.proj.weight")
                L["icomp"] = self.compressor(get, vec, f"{p}.indexer_compressor", r, self.ihd)
            L["router"] = get(f"{p}.ffn_gate_inp.weight")
            if i < self.nhash:
                info = t[f"{p}.ffn_gate_tid2eid.weight"]
                cnt = int(np.prod(info[1]))
                L["tid2eid"] = np.frombuffer(data, dtype=np.int32, count=cnt, offset=info[2]).reshape(-1, self.used)
                L["probs_b"] = None
            else:
                L["probs_b"] = vec(f"{p}.exp_probs_b.bias")
            L["exps"] = [t[f"{p}.ffn_{n}_exps.weight"] for n in ("gate", "up", "down")]
            L["sh"] = [get(f"{p}.ffn_{n}_shexp.weight") for n in ("gate", "up", "down")]
            self.L.append(L)
        self.embed_t = t["token_embd.weight"]
        self.out_norm = vec("output_norm.weight")
        self.head = get("output.weight")
        self.hhead = (get("output_hc_fn.weight"), vec("output_hc_base.weight"), vec("output_hc_scale.weight"))
        self.cfg = {"eos_token_id": stop_ids(meta)}

    @staticmethod
    def compressor(get, vec, p, r, d):
        coff = 2 if r == 4 else 1
        return {"kv": get(f"{p}_kv.weight"), "gate": get(f"{p}_gate.weight"),
                "ape": vec(f"{p}_ape.weight").reshape(r, coff * d), "norm": vec(f"{p}_norm.weight"),
                "rows": [], "blocks": [], "r": r, "d": d}

    def rms(self, x, w=None):
        y = x / np.sqrt(np.mean(x * x) + self.eps)
        return y * w if w is not None else y

    @staticmethod
    def swiglu(gt, u, lim):
        if lim > 0.0:
            gt = np.minimum(gt, lim)
            u = np.clip(u, -lim, lim)
        return gt / (1.0 + np.exp(-gt)) * u

    def turn(self, x, pos, inv, back=False):
        """Pairs (2i, 2i + 1) of the last `rd` features of each row of x turned by position pos."""
        out = x.copy()
        ang = pos * inv
        c, s = np.cos(ang), np.sin(ang)
        if back:
            s = -s
        a, b = x[..., -self.rd::2], x[..., -self.rd + 1::2]
        out[..., -self.rd::2] = a * c - b * s
        out[..., -self.rd + 1::2] = b * c + a * s
        return out

    def hc_pre(self, xs, maps):
        fn, base, sc = maps
        hc = self.hc
        m = fn @ self.rms(np.concatenate(xs))
        sig = lambda v: 1.0 / (1.0 + np.exp(-v))
        pre = sig(m[:hc] * sc[0] + base[:hc]) + self.heps
        post = 2.0 * sig(m[hc:2 * hc] * sc[1] + base[hc:2 * hc])
        c = (m[2 * hc:] * sc[2] + base[2 * hc:]).reshape(hc, hc)  # [src][dst]
        c = np.exp(c - c.max(axis=1, keepdims=True))
        c = c / c.sum(axis=1, keepdims=True) + self.heps
        c = c / (c.sum(axis=0, keepdims=True) + self.heps)
        for _ in range(1, self.iters):
            c = c / (c.sum(axis=1, keepdims=True) + self.heps)
            c = c / (c.sum(axis=0, keepdims=True) + self.heps)
        return sum(pre[h] * xs[h] for h in range(hc)), post, c

    def hc_post(self, y, xs, post, c):
        return [post[d] * y + sum(c[s, d] * xs[s] for s in range(self.hc)) for d in range(self.hc)]

    def compress(self, C, h, pos):
        """Adds position pos's compressor row; when it completes a block, the block's key."""
        r, d = C["r"], C["d"]
        C["rows"].append((C["kv"] @ h, C["gate"] @ h + C["ape"][pos % r]))
        if (pos + 1) % r:
            return
        j = pos // r
        rows = C["rows"][j * r:(j + 1) * r]
        if r == 4:
            kv = [x[0][d:] for x in rows]
            sc = [x[1][d:] for x in rows]
            if j > 0:
                prev = C["rows"][(j - 1) * r:j * r]
                kv = [x[0][:d] for x in prev] + kv
                sc = [x[1][:d] for x in prev] + sc
        else:
            kv = [x[0] for x in rows]
            sc = [x[1] for x in rows]
        kv, sc = np.array(kv), np.array(sc)
        pr = np.exp(sc - sc.max(axis=0))
        pr = pr / pr.sum(axis=0)
        key = self.rms((pr * kv).sum(axis=0), C["norm"])
        key = self.turn(key, j * r, self.inv_comp)
        C["blocks"].append(f16(key) if self.kv16 else key)

    def attn(self, L, h, pos):
        nh, hd = self.nh, self.hd
        qr = self.rms(L["qa"] @ h, L["qan"])
        q = (L["qb"] @ qr).reshape(nh, hd)
        q = q / np.sqrt(np.mean(q * q, axis=1, keepdims=True) + self.eps)
        q = self.turn(q, pos, L["inv"])
        k = self.turn(self.rms(L["kv"] @ h, L["kvn"]), pos, L["inv"])
        L["raw"].append(f16(k) if self.kv16 else k)
        keys = L["raw"][max(0, pos + 1 - self.win):]
        r = L["r"]
        if r:
            self.compress(L["comp"], h, pos)
            blocks = L["comp"]["blocks"]
            if r == 4:
                self.compress(L["icomp"], h, pos)
                ik = L["icomp"]["blocks"]
                if ik:
                    iq = self.turn((L["iqb"] @ qr).reshape(self.nih, self.ihd), pos, self.inv_comp)
                    iw = (L["ip"] @ h) / np.sqrt(self.nih * self.ihd)
                    sc = [np.sum(np.maximum(iq @ kk, 0.0) * iw) for kk in ik]
                    pick = sorted(range(len(ik)), key=lambda s: (-sc[s], s))[:self.top]
                    keys = keys + [blocks[j] for j in sorted(pick)]
            else:
                keys = keys + blocks
        K = np.array(keys)
        out = np.empty((nh, hd))
        for hh in range(nh):
            s = K @ q[hh] / np.sqrt(hd)
            mx = max(s.max(), L["sinks"][hh])
            e = np.exp(s - mx)
            pr = e / (e.sum() + np.exp(L["sinks"][hh] - mx))
            out[hh] = pr @ K
        out = self.turn(out, pos, L["inv"], back=True)
        gd = nh * hd // self.groups
        o = out.reshape(-1)
        oa = np.concatenate([L["oa"][g * self.orank:(g + 1) * self.orank] @ o[g * gd:(g + 1) * gd]
                             for g in range(self.groups)])
        return L["ob"] @ oa

    def moe(self, L, h, tok):
        lg = L["router"] @ h
        probs = np.sqrt(np.where(lg > 20.0, lg, np.log1p(np.exp(np.minimum(lg, 20.0)))))
        if "tid2eid" in L:
            ids = [int(e) for e in L["tid2eid"][tok]]
        else:
            sel = probs + L["probs_b"]
            ids = sorted(range(len(sel)), key=lambda e: (-sel[e], e))[:self.used]
        w = np.array([probs[e] for e in ids])
        if self.norm_w:
            w = w / max(w.sum(), 6.103515625e-5)
        if self.scale and self.scale != 1.0:
            w = w * self.scale
        out = np.zeros(len(h))
        for j, e in enumerate(ids):
            wg, wu, wd = (self.expert(info, e) for info in L["exps"])
            out += w[j] * (wd @ self.swiglu(wg @ h, wu @ h, L["lim_e"]))
        sg, su, sd = L["sh"]
        return out + sd @ self.swiglu(sg @ h, su @ h, L["lim_s"])

    def expert(self, info, e):
        """Expert e's rows of a 3-D experts tensor, dequantized once."""
        cache = self.__dict__.setdefault("ecache", {})
        key = (info[2], e)
        if key not in cache:
            n = info[1][1]
            cache[key] = dequant_rows(self.data, info, e * n, (e + 1) * n).astype(np.float64)
        return cache[key]

    def step(self, tok, pos):
        x = dequant_rows(self.data, self.embed_t, tok, tok + 1).astype(np.float64).reshape(-1)
        xs = [x.copy() for _ in range(self.hc)]
        for L in self.L:
            cur, post, c = self.hc_pre(xs, L["hca"])
            xs = self.hc_post(self.attn(L, self.rms(cur, L["an"]), pos), xs, post, c)
            cur, post, c = self.hc_pre(xs, L["hcf"])
            xs = self.hc_post(self.moe(L, self.rms(cur, L["fn"]), tok), xs, post, c)
        fn, base, sc = self.hhead
        w = 1.0 / (1.0 + np.exp(-((fn @ self.rms(np.concatenate(xs))) * sc[0] + base))) + self.heps
        return self.head @ self.rms(sum(w[h] * xs[h] for h in range(self.hc)), self.out_norm)
