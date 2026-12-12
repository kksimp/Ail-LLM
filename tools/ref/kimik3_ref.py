"""Kimi K3 (kimi-k3) and K3.1 (kimi-k31) in float64, as llama.cpp's graphs compute them
(src/models/kimi-k3.cpp, kimi-k31.cpp). The reference for src/llm/kimik3.ail.

Layers are Kimi Linear's delta attention (KDA; `head_count_kv` 0) or latent attention (MLA) with
no rotation. KDA's decay is `lower_bound * sigmoid(-a (f_b(f_a(x)) + dt))` a key feature, its
heads' RMS-normed outputs times the sigmoid of one full-rank gate `ssm_g`. MLA's output is times
the sigmoid of `attn_gate` of the layer's normed input before `attn_output`. The residual is
attention over depth: the raw input of every `attn_res.block_size`-th layer is banked (and the
stream restarts from that layer's attention output), and each attention, MLP and the output read
a softmax mix of the banked states and the current one, scored by `rms_norm(state) . score`.
MLPs use SiTU, `b tanh(g / b) sigmoid(g) * lb tanh(u / lb)`; the experts run in a latent width
(`ffn_routed_down`, then `ffn_routed_norm` and `ffn_routed_up` after the weighted sum) on
sigmoid routing with a selection bias, the router and the shared experts at full width.

K3.1's indexer (DSA) keeps the top `attention.indexer.top_k` positions of each attention layer
whose `attention.indexer.types` entry is true (all by default): position s scores
`sum_h relu(iq_h . ik_s) iw_h`, with `iq = indexer.attn_q_b` of the normed q latent,
`ik = LayerNorm(indexer.attn_k h)` (eps `attention.layer_norm_epsilon`, 1e-5 by default) kept per
position, and `iw = indexer.proj h / sqrt(heads * key_length)`; the highest scores win (ties to the
lower position). A layer without an indexer attends to the positions the one before it picked.
Attention then reads only the picked positions."""
import numpy as np

from gguf_ref import dequant, dequant_rows, read_gguf, stop_ids


class KimiK3Model:
    def __init__(self, path):
        from gguf_ref import GModel
        data, meta, t = read_gguf(path)
        self.data, self.t = data, t
        arch = meta["general.architecture"]
        g = lambda k, d=None: meta.get(f"{arch}.{k}", d)
        get = lambda name: GModel.cached(path, data, t[name]).astype(np.float64)
        vec = lambda name: dequant(data, t[name]).astype(np.float64).reshape(-1)
        opt = lambda name: get(name) if name in t else None
        self.n_layers = g("block_count")
        self.dim = g("embedding_length")
        self.eps = g("attention.layer_norm_rms_epsilon")
        self.nh = g("attention.head_count")
        kv = g("attention.head_count_kv")
        self.hk = g("kda.head_dim")
        self.lb = float(g("kda.gate_lower_bound", 0.0))
        self.rank = g("attention.kv_lora_rank")
        self.rope = g("rope.dimension_count")
        self.kq = 1.0 / np.sqrt(g("attention.key_length_mla"))
        self.block = g("attn_res.block_size", 0)
        self.beta = g("activation.situ_beta")
        self.lbeta = g("activation.situ_linear_beta")
        self.lead = g("leading_dense_block_count", 0)
        self.used = g("expert_used_count")
        self.n_exp = g("expert_count")
        self.norm_w = bool(g("expert_weights_norm", False))
        self.scale = g("expert_weights_scale", 0.0)
        self.gating = g("expert_gating_func")
        self.top_k = g("attention.indexer.top_k", 0)
        self.ieps = float(g("attention.layer_norm_epsilon", 1e-5))
        self.nih = g("attention.indexer.head_count", 0)
        self.L = []
        for i in range(self.n_layers):
            p = f"blk.{i}"
            L = {"an": vec(f"{p}.attn_norm.weight"), "fn": vec(f"{p}.ffn_norm.weight"),
                 "ars": vec(f"{p}.attn_res_score.weight") if self.block else None,
                 "frs": vec(f"{p}.ffn_res_score.weight") if self.block else None,
                 "o": get(f"{p}.attn_output.weight")}
            L["kda"] = (kv[i] if isinstance(kv, list) else kv) == 0
            if L["kda"]:
                for k, n in (("q", "attn_q"), ("k", "attn_k"), ("v", "attn_v"), ("fa", "ssm_f_a"),
                             ("fb", "ssm_f_b"), ("g", "ssm_g"), ("beta", "ssm_beta")):
                    L[k] = get(f"{p}.{n}.weight")
                L["conv"] = [vec(f"{p}.ssm_conv1d_{c}.weight").reshape(self.nh * self.hk, -1) for c in "qkv"]
                L["dt"], L["a"], L["norm"] = vec(f"{p}.ssm_dt.bias"), vec(f"{p}.ssm_a"), vec(f"{p}.ssm_norm.weight")
                L["hist"], L["S"] = [[], [], []], np.zeros((self.nh, self.hk, self.hk))
            else:
                L["qa"], L["qan"], L["qb"] = get(f"{p}.attn_q_a.weight"), vec(f"{p}.attn_q_a_norm.weight"), get(f"{p}.attn_q_b.weight")
                L["kva"], L["kvn"] = get(f"{p}.attn_kv_a_mqa.weight"), vec(f"{p}.attn_kv_a_norm.weight")
                L["kb"] = dequant(data, t[f"{p}.attn_k_b.weight"]).astype(np.float64).reshape(self.nh, self.rank, -1)
                L["vb"] = dequant(data, t[f"{p}.attn_v_b.weight"]).astype(np.float64).reshape(self.nh, -1, self.rank)
                L["gate"] = opt(f"{p}.attn_gate.weight")
                L["keys"] = []
                if self.top_k and f"{p}.indexer.attn_q_b.weight" in t:
                    L["iqb"], L["ik"], L["ip"] = (get(f"{p}.indexer.{n}.weight") for n in ("attn_q_b", "attn_k", "proj"))
                    L["ikn"], L["iknb"] = vec(f"{p}.indexer.k_norm.weight"), vec(f"{p}.indexer.k_norm.bias")
                    L["ikeys"] = []
            if i < self.lead:
                L["dense"] = [get(f"{p}.ffn_{n}.weight") for n in ("gate", "up", "down")]
            else:
                L["dense"] = None
                L["router"] = get(f"{p}.ffn_gate_inp.weight")
                L["probs_b"] = vec(f"{p}.exp_probs_b.bias") if f"{p}.exp_probs_b.bias" in t else None
                L["rd"], L["ru"] = get(f"{p}.ffn_routed_down.weight"), get(f"{p}.ffn_routed_up.weight")
                L["rn"] = vec(f"{p}.ffn_routed_norm.weight") if f"{p}.ffn_routed_norm.weight" in t else None
                L["exps"] = [t[f"{p}.ffn_{n}_exps.weight"] for n in ("gate", "up", "down")]
                L["sh"] = [opt(f"{p}.ffn_{n}_shexp.weight") for n in ("gate", "up", "down")]
            self.L.append(L)
        self.embed_t = t["token_embd.weight"]
        self.out_norm = vec("output_norm.weight")
        self.out_rs = vec("output_res_score.weight") if self.block else None
        self.head = get("output.weight")
        self.cfg = {"eos_token_id": stop_ids(meta)}

    def rms(self, x, w=None):
        y = x / np.sqrt(np.mean(x * x) + self.eps)
        return y * w if w is not None else y

    def situ(self, gt, u):
        a = self.beta * np.tanh(gt / self.beta) / (1.0 + np.exp(-gt))
        if self.lbeta > 0.0:
            u = self.lbeta * np.tanh(u / self.lbeta)
        return a * u

    def mix(self, bank, cur, w):
        """llama.cpp's res_mix: the banked states and `cur`, weighed by the softmax of their
        RMS-normed dot with `w`; the sum of the raw states."""
        if not bank:
            return cur
        st = bank + [cur]
        sc = np.array([np.sum(self.rms(s) * w) for s in st])
        e = np.exp(sc - sc.max())
        pr = e / e.sum()
        return sum(pr[k] * st[k] for k in range(len(st)))

    def kda(self, L, h):
        nh, hk = self.nh, self.hk
        cs = []
        for j, W in enumerate((L["q"], L["k"], L["v"])):
            L["hist"][j].append(W @ h)
            w = L["conv"][j]
            dc = w.shape[1]
            c = np.zeros(nh * hk)
            for k in range(dc):
                idx = len(L["hist"][j]) - dc + k
                if idx >= 0:
                    c = c + L["hist"][j][idx] * w[:, k]
            cs.append(c / (1.0 + np.exp(-c)))
        x = L["fb"] @ (L["fa"] @ h) + L["dt"]
        gate = self.lb / (1.0 + np.exp(x.reshape(nh, hk) * L["a"][:, None]))
        beta = 1.0 / (1.0 + np.exp(-(L["beta"] @ h)))
        z = L["g"] @ h
        l2 = lambda v: v / np.sqrt(np.sum(v * v) + self.eps)
        out = np.empty((nh, hk))
        for hh in range(nh):
            q = l2(cs[0][hh * hk:(hh + 1) * hk])
            k = l2(cs[1][hh * hk:(hh + 1) * hk])
            v = cs[2][hh * hk:(hh + 1) * hk]
            S = L["S"][hh] * np.exp(gate[hh])
            S = S + np.outer((v - S @ k) * beta[hh], k)
            L["S"][hh] = S
            o = S @ q / np.sqrt(hk)
            zz = z[hh * hk:(hh + 1) * hk]
            out[hh] = self.rms(o, L["norm"]) / (1.0 + np.exp(-zz))
        return L["o"] @ out.reshape(-1)

    def mla(self, L, h):
        nh, rank, rope = self.nh, self.rank, self.rope
        qr = self.rms(L["qa"] @ h, L["qan"])
        q = (L["qb"] @ qr).reshape(nh, -1)
        nope = q.shape[1] - rope
        kva = L["kva"] @ h
        c = self.rms(kva[:rank], L["kvn"])
        L["keys"].append((c, kva[rank:rank + rope]))
        n = len(L["keys"])
        if "iqb" in L:
            ik = L["ik"] @ h
            ik = ik - ik.mean()
            L["ikeys"].append(ik / np.sqrt(np.mean(ik * ik) + self.ieps) * L["ikn"] + L["iknb"])
            if n > self.top_k:
                iq = (L["iqb"] @ qr).reshape(self.nih, -1)
                iw = (L["ip"] @ h) / np.sqrt(iq.size)
                sc = [np.sum(np.maximum(iq @ k, 0.0) * iw) for k in L["ikeys"]]
                self.sel = sorted(sorted(range(n), key=lambda s: (-sc[s], s))[:self.top_k])
            else:
                self.sel = None
        sel = self.sel if self.top_k and n > self.top_k else range(n)
        keys = [L["keys"][s] for s in sel]
        out = []
        for hh in range(nh):
            qa = L["kb"][hh] @ q[hh, :nope]
            sc = np.array([(qa @ cc + q[hh, nope:] @ pe) * self.kq for cc, pe in keys])
            e = np.exp(sc - sc.max())
            pr = e / e.sum()
            lat = sum(pr[j] * keys[j][0] for j in range(len(pr)))
            out.append(L["vb"][hh] @ lat)
        att = np.concatenate(out)
        if L["gate"] is not None:
            att = att / (1.0 + np.exp(-(L["gate"] @ h)))
        return L["o"] @ att

    def moe(self, L, h):
        lg = L["router"] @ h
        probs = 1.0 / (1.0 + np.exp(-lg)) if self.gating == 2 else np.exp(lg - lg.max()) / np.exp(lg - lg.max()).sum()
        sel = probs + L["probs_b"] if L["probs_b"] is not None else probs
        ids = sorted(range(len(sel)), key=lambda e: (-sel[e], e))[:self.used]
        w = np.array([probs[e] for e in ids])
        if self.norm_w:
            w = w / max(w.sum(), 6.103515625e-5)
        if self.scale and self.scale != 1.0:
            w = w * self.scale
        x = L["rd"] @ h
        out = np.zeros(len(x))
        for j, e in enumerate(ids):
            wg, wu, wd = (self.expert(info, e) for info in L["exps"])
            out += w[j] * (wd @ self.situ(wg @ x, wu @ x))
        if L["rn"] is not None:
            out = self.rms(out, L["rn"])
        y = L["ru"] @ out
        if L["sh"][0] is not None:
            y = y + L["sh"][2] @ self.situ(L["sh"][0] @ h, L["sh"][1] @ h)
        return y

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
        bank = []
        for i, L in enumerate(self.L):
            cur = self.mix(bank, x, L["ars"]) if self.block else x
            banked = self.block > 0 and i % self.block == 0
            if banked:
                bank.append(x)
            h = self.rms(cur, L["an"])
            a = self.kda(L, h) if L["kda"] else self.mla(L, h)
            x = a if banked else x + a
            cur = self.mix(bank, x, L["frs"]) if self.block else x
            h2 = self.rms(cur, L["fn"])
            if L["dense"] is not None:
                gt, u, dn = L["dense"]
                f = dn @ self.situ(gt @ h2, u @ h2)
            else:
                f = self.moe(L, h2)
            x = x + f
        if self.block:
            x = self.mix(bank, x, self.out_rs)
        return self.head @ self.rms(x, self.out_norm)
