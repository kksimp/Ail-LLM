"""ERNIE 5.5 Flash (ernie5_5) in float64, one token at a time, as the model's graph in SGLang computes it
(sglang/srt/models/ernie55.py, Apache-2.0). The reference for src/llm/ernie5.ail.

The streams, and the attention of the layers whose `attention.compress_ratios` entry is not 0, are DeepSeek
V4's (ds4_ref.py); the stream norms divide by sqrt(mean square) + eps. The other layers are latent
attention with DeepSeek 3.2's indexer: per head, the key is `attn_k_b[h]` the normed latent joined by the
shared rotated features (pairs, plain RoPE), the value `attn_v_b[h]` of it; a sink adds a logit with no
value. Past `indexer.top_k` positions attention reads the best of `sum_h relu(iq_h . ik) iw_h`, the
indexer's queries and keys turned by halves on their first `rope.dimension_count` features.

Heads are mixed by `attn_vha`, and sigmoid(`attn_gate` of the normed query latent) multiplies the output
of `attn_output_a`, or the mixed heads on a latent layer. MLPs are SiTU, the experts in a latent width with
the shared one at full width; an expert's score is the sum of two routers' sigmoids, picked with
`exp_probs_b` added, normalised over the picked and times `exp_scale`. `logit_multimax` bends the logits."""
import numpy as np

from ds4_ref import Ds4Model
from gguf_ref import dequant, dequant_rows, read_gguf, stop_ids

sig = lambda v: 1.0 / (1.0 + np.exp(-v))


class Ernie5Model(Ds4Model):
    def __init__(self, path):
        from gguf_ref import GModel
        self.kv16 = False
        self.data, meta, t = read_gguf(path)
        self.t = t
        g = lambda k, d=None: meta.get(f"ernie5_5.{k}", d)
        get = lambda n: GModel.cached(path, self.data, t[n + ".weight"]).astype(np.float64)
        vec = lambda n: dequant(self.data, t[n]).astype(np.float64).reshape(-1)
        a = lambda k: g(f"attention.{k}")
        self.nh, self.hd, self.eps = a("head_count"), a("key_length_swa"), a("layer_norm_rms_epsilon")
        self.rd, self.win = g("rope.dimension_count"), a("sliding_window")
        self.groups, self.orank = a("output_group_count"), a("output_lora_rank")
        self.hk, self.vd, self.rank = a("key_length_mla"), a("value_length_mla"), a("kv_lora_rank")
        self.nih, self.ihd, self.top = (a(f"indexer.{k}") for k in ("head_count", "key_length", "top_k"))
        self.hc, self.iters, self.heps = (g(f"hyper_connection.{k}") for k in ("count", "sinkhorn_iterations", "epsilon"))
        self.used, self.b, self.lb = g("expert_used_count"), g("activation.situ_beta"), g("activation.situ_linear_beta")
        self.mm = g("logit_multimax")
        half = np.arange(self.rd // 2) * 2.0 / self.rd
        self.inv = g("rope.freq_base") ** -half
        cb, orig = a("compress_rope_freq_base"), g("rope.scaling.original_context_length")
        corr = lambda beta: self.rd * np.log(orig / (beta * 2 * np.pi)) / (2 * np.log(cb))
        lo = max(0.0, np.floor(corr(g("rope.scaling.yarn_beta_fast"))))
        hi = min(self.rd - 1.0, np.ceil(corr(g("rope.scaling.yarn_beta_slow"))))
        ramp = np.clip((np.arange(self.rd // 2) - lo) / max(0.001, hi - lo), 0.0, 1.0)
        self.inv_comp = cb ** -half * (ramp / g("rope.scaling.factor") + 1.0 - ramp)
        self.lead, self.ratios, self.get, self.vec = g("leading_dense_block_count"), a("compress_ratios"), get, vec
        self.L = [self.layer(i) for i in range(len(self.ratios))]
        self.head, self.out_norm = get("output"), vec("output_norm.weight")
        self.hhead = (get("output_hc_fn"), vec("output_hc_base.weight"), vec("output_hc_scale.weight"))
        self.cfg = {"eos_token_id": stop_ids(meta)}

    def layer(self, i):
        p, r = f"blk.{i}.", self.ratios[i]
        L = {"r": r, "inv": self.inv_comp, "raw": [], "an": self.vec(p + "attn_norm.weight"), "fn": self.vec(p + "ffn_norm.weight"),
             "sinks": self.vec(p + "attn_sinks.weight"), "mix": self.vec(p + "attn_vha.weight").reshape(self.nh, self.nh),
             "qan": self.vec(p + "attn_q_a_norm.weight"), "kvn": self.vec(p + "attn_kv_a_norm.weight")}
        for s in ("attn", "ffn"):
            L["hc_" + s] = (self.get(f"{p}hc_{s}_fn"), self.vec(f"{p}hc_{s}_base.weight"), self.vec(f"{p}hc_{s}_scale.weight"))
        names = {"qa": "attn_q_a", "qb": "attn_q_b", "gate": "attn_gate"}
        if r:
            names.update(kv="attn_kv", oa="attn_output_a", ob="attn_output_b")
            L["comp"] = self.compressor(lambda n: self.get(n[:-7]), self.vec, p + "attn_compressor", r, self.hd)
        else:
            names.update(kva="attn_kv_a_mqa", o="attn_output", iqb="indexer.attn_q_b", ik="indexer.attn_k", ip="indexer.proj")
            L["kb"] = self.get(p + "attn_k_b").reshape(self.nh, self.rank, self.hk - self.rd)
            L["vb"] = self.get(p + "attn_v_b").reshape(self.nh, self.vd, self.rank)
            L["ikn"], L["ikb"] = self.vec(p + "indexer.k_norm.weight"), self.vec(p + "indexer.k_norm.bias")
            L["ks"], L["vs"], L["iks"] = [], [], []
        if i < self.lead:
            L["mlp"] = [self.get(f"{p}ffn_{n}") for n in ("gate", "up", "down")]
        else:
            names.update(router="ffn_gate_inp", rd="ffn_routed_down", ru="ffn_routed_up")
            L["sh"] = [self.get(f"{p}ffn_{n}_shexp") for n in ("gate", "up", "down")]
            L["exps"] = [self.t[f"{p}ffn_{n}_exps.weight"] for n in ("gate", "up", "down")]
            L["rn"], L["bias"] = self.vec(p + "ffn_routed_norm.weight"), self.vec(p + "exp_probs_b.bias")
            L["scale"] = self.vec(p + "exp_scale.weight")
        L.update({k: self.get(p + n) for k, n in names.items()})
        return L

    def flat(self, xs):
        x = np.concatenate(xs)
        return x / (np.sqrt(np.mean(x * x)) + self.eps)

    def hc_pre(self, xs, maps):
        (fn, base, sc), hc = maps, self.hc
        m = fn @ self.flat(xs) * np.repeat(sc, [hc, hc, hc * hc]) + base
        pre = sig(m[:hc]) + self.heps
        c = m[2 * hc:].reshape(hc, hc)  # [src][dst]
        c = np.exp(c - c.max(1, keepdims=True))
        c = c / c.sum(1, keepdims=True) + self.heps
        c = c / (c.sum(0, keepdims=True) + self.heps)
        for _ in range(1, self.iters):
            c = c / (c.sum(1, keepdims=True) + self.heps)
            c = c / (c.sum(0, keepdims=True) + self.heps)
        return sum(p * x for p, x in zip(pre, xs)), 2.0 * sig(m[hc:2 * hc]), c

    def soft(self, s, sinks, vals):
        """Each head's softmax of its scores s[h] with its sink, over vals[h]."""
        mx = np.maximum(s.max(1), sinks)[:, None]
        e = np.exp(s - mx)
        return np.einsum("hn,hnd->hd", e / (e.sum(1, keepdims=True) + np.exp(sinks[:, None] - mx)), vals)

    def compressed(self, L, h, pos):
        nh = self.nh
        qr = self.rms(L["qa"] @ h, L["qan"])
        q = (L["qb"] @ qr).reshape(nh, self.hd)
        q = self.turn(q / np.sqrt(np.mean(q * q, 1, keepdims=True) + self.eps), pos, self.inv_comp)
        L["raw"].append(self.turn(self.rms(L["kv"] @ h, L["kvn"]), pos, self.inv_comp))
        self.compress(L["comp"], h, pos)
        K = np.array(L["raw"][-self.win:] + L["comp"]["blocks"])
        o = self.soft(q @ K.T / np.sqrt(self.hd), L["sinks"], np.broadcast_to(K, (nh,) + K.shape))
        o = L["mix"] @ self.turn(o, pos, self.inv_comp, back=True)
        o = np.einsum("gri,gi->gr", L["oa"].reshape(self.groups, self.orank, -1), o.reshape(self.groups, -1))
        return L["ob"] @ (o.reshape(-1) * sig(L["gate"] @ qr))

    def halves(self, x, pos):
        n, y = self.rd // 2, x.copy()
        c, s = np.cos(pos * self.inv), np.sin(pos * self.inv)
        y[..., :n], y[..., n:2 * n] = x[..., :n] * c - x[..., n:2 * n] * s, x[..., n:2 * n] * c + x[..., :n] * s
        return y

    def latent(self, L, h, pos):
        nh, nope = self.nh, self.hk - self.rd
        qr = self.rms(L["qa"] @ h, L["qan"])
        q = self.turn((L["qb"] @ qr).reshape(nh, self.hk), pos, self.inv)
        kva = L["kva"] @ h
        lat = self.rms(kva[:self.rank], L["kvn"])
        pe = self.turn(kva[None, self.rank:], pos, self.inv)
        L["ks"].append(np.concatenate([np.einsum("hrn,r->hn", L["kb"], lat), np.repeat(pe, nh, 0)], 1))
        L["vs"].append(L["vb"] @ lat)
        ik = L["ik"] @ h
        ik = (ik - ik.mean()) / np.sqrt(ik.var() + 1e-6) * L["ikn"] + L["ikb"]
        L["iks"].append(self.halves(ik, pos))
        pick = range(pos + 1)
        if pos + 1 > self.top:
            iq = self.halves((L["iqb"] @ qr).reshape(self.nih, self.ihd), pos)
            sc = np.maximum(np.array(L["iks"]) @ iq.T, 0.0) @ (L["ip"] @ h / np.sqrt(self.nih * self.ihd))
            pick = sorted(sorted(pick, key=lambda s: (-sc[s], s))[:self.top])
        K = np.array([L["ks"][s] for s in pick]).transpose(1, 0, 2)
        V = np.array([L["vs"][s] for s in pick]).transpose(1, 0, 2)
        o = self.soft(np.einsum("hd,hnd->hn", q, K) / np.sqrt(self.hk), L["sinks"], V)
        return L["o"] @ ((L["mix"] @ o).reshape(-1) * sig(L["gate"] @ qr))

    def situ(self, w, x):
        g, u = w[0] @ x, w[1] @ x
        return w[2] @ (self.b * np.tanh(g / self.b) * sig(g) * self.lb * np.tanh(u / self.lb))

    def experts(self, L, h):
        p = sig(L["router"] @ h).reshape(2, -1).sum(0)
        sel = p + L["bias"]
        ids = sorted(range(len(p)), key=lambda e: (-sel[e], e))[:self.used]
        w = p[ids] / p[ids].sum() * L["scale"][ids]
        x = L["rd"] @ h
        y = sum(wi * self.situ([self.expert(info, e) for info in L["exps"]], x) for wi, e in zip(w, ids))
        return L["ru"] @ self.rms(y, L["rn"]) + self.situ(L["sh"], h)

    def step(self, tok, pos):
        x = dequant_rows(self.data, self.t["token_embd.weight"], tok, tok + 1).astype(np.float64).reshape(-1)
        xs = [x] * self.hc
        for L in self.L:
            cur, post, c = self.hc_pre(xs, L["hc_attn"])
            xs = self.hc_post((self.compressed if L["r"] else self.latent)(L, self.rms(cur, L["an"]), pos), xs, post, c)
            cur, post, c = self.hc_pre(xs, L["hc_ffn"])
            h = self.rms(cur, L["fn"])
            xs = self.hc_post(self.situ(L["mlp"], h) if "mlp" in L else self.experts(L, h), xs, post, c)
        fn, base, sc = self.hhead
        pre = sig(fn @ self.flat(xs) * sc[0] + base) + self.heps
        x = self.head @ self.rms(sum(p * v for p, v in zip(pre, xs)), self.out_norm)
        r, k, relu = self.mm[:4], self.mm[4:], lambda v: np.maximum(v, 0.0)
        return x + k[0] * relu(r[0] - x) + k[1] * relu(x - r[1]) + k[2] * relu(r[2] - x) ** 2 + k[3] * relu(x - r[3]) ** 2
