"""GLM-5.3-Flash (glm5-next) in float64, as llama.cpp's graph computes it
(src/models/glm5-next.cpp). The reference for src/llm/g5n.ail.

Layers are Kimi Linear's delta attention (KDA; `head_count_kv` 0) or latent attention (MLA) with
no rotation. KDA's decay is `lower_bound * sigmoid(-a (f_b(f_a(x)) + dt))` a key feature (or
`softplus(f + dt) * a` without a lower bound), queries and keys L2-normed with 1e-6, the heads'
RMS-normed outputs times the sigmoid of `g_b(g_a(x))`. The first `leading_dense_block_count`
MLPs are dense, the rest sigmoid-routed experts with a selection bias and a shared expert; every
SwiGLU limit clamps the gate before the SiLU: `silu(min(g, L)) * clamp(u, -L, L)`.

The hidden state is `hyper_connection.count` streams (mHC). Before each attention and MLP,
`hc_*_fn` of the streams' RMS norm (all as one vector) gives read weights
`sigmoid(m * scale0 + base) + eps`, write weights `2 sigmoid(m * scale1 + base)` and a mix
`m * scale2 + base` (`mix[dst + src * hc]`), Sinkhorn-normalised: a softmax over the destinations,
plus eps, the destinations' sums to one, then `iters - 1` rounds of the sources' and the
destinations'. The sublayer reads the weighted sum of the streams; stream dst becomes
`post[dst] * out + sum_src mix[dst, src] * stream_src`. The output norm reads the streams' mean.

The indexer scores pools of `kpool` consecutive positions. A pool's key is, feature by feature,
the softmax over its members of `indexer_compressor_gate x + indexer_compressor_ape[member]`
times the members' keys `LayerNorm(indexer.attn_k x)`. Pool j counts once complete; it scores
`sum_h relu(iq_h . key_j) iw_h` (`iq = indexer.attn_q_b` of the normed q latent,
`iw = indexer.proj x / sqrt(heads * key_length)`); the best `top_k / kpool` (ties to the lower
pool) and, with `kpool_select_tail`, the positions of the pool still filling are the positions
attention reads.

Hy4 (hy_v4, src/models/hy-v4.cpp) has the same streams without the mix (iHC): stream i becomes
`stream_i + post_i * out`, `post = magnitude * sigmoid(m * scale1 + base) + eps`, and the output
norm reads the streams weighted by `sigmoid(output_hc_fn . rms(streams) * scale + base) + eps`.
Its attention is DeepSeek 2's latent attention (the last `rope.dimension_count` query and key
features turned in pairs) with a sink logit a head and the output times `sigmoid(attn_gate x)`;
past `top_k` positions DeepSeek's indexer picks them (scores `sum_h relu(iq_h . ik_s) iw_h` of
every position, keys LayerNorm-ed with the RMS epsilon, queries and keys turned on their last
`rope.dimension_count` features in pairs); a layer without an indexer reads the last pick."""
import numpy as np

from gguf_ref import dequant, dequant_rows, read_gguf, stop_ids


class G5Model:
    def __init__(self, path):
        from gguf_ref import GModel
        data, meta, t = read_gguf(path)
        self.data, self.t = data, t
        arch = meta["general.architecture"]
        g = lambda k, d=None: meta.get(f"{arch}.{k}", d)
        get = lambda name: GModel.cached(path, data, t[name]).astype(np.float64)
        vec = lambda name: dequant(data, t[name]).astype(np.float64).reshape(-1)
        self.n_layers = g("block_count")
        self.dim = g("embedding_length")
        self.eps = g("attention.layer_norm_rms_epsilon")
        self.nh = g("attention.head_count")
        kv = g("attention.head_count_kv")
        self.hk = g("kda.head_dim")
        self.lb = g("kda.gate_lower_bound")
        self.rank = g("attention.kv_lora_rank")
        self.kq = 1.0 / np.sqrt(g("attention.key_length_mla"))
        self.lead = g("leading_dense_block_count", 0)
        self.used = g("expert_used_count")
        self.norm_w = bool(g("expert_weights_norm", False))
        self.scale = g("expert_weights_scale", 0.0)
        self.top_k = g("attention.indexer.top_k")
        self.ieps = float(g("attention.layer_norm_epsilon", 1e-5))
        self.nih = g("attention.indexer.head_count")
        self.kpool = g("attention.indexer.kpool")
        self.tail = bool(g("attention.indexer.kpool_select_tail", False))
        self.hc = g("hyper_connection.count")
        self.iters = g("hyper_connection.sinkhorn_iterations")
        self.heps = float(g("hyper_connection.epsilon"))
        self.ihc = arch == "hy_v4"
        self.mag = float(g("hyper_connection.magnitude", 2.0))
        if self.ihc:
            self.ieps = self.eps
            self.top_k = g("attention.indexer.top_k", 0)
            self.rot = g("rope.dimension_count")
            self.inv = g("rope.freq_base", 10000.0) ** (-np.arange(0, self.rot, 2, dtype=np.float64) / self.rot)
            self.hhead = (get("output_hc_fn.weight"), vec("output_hc_base.weight"), vec("output_hc_scale.weight"))
        lim = lambda k, i: (lambda v: v[i] if isinstance(v, list) else v)(g(k, 0.0))
        self.L = []
        for i in range(self.n_layers):
            p = f"blk.{i}"
            L = {"an": vec(f"{p}.attn_norm.weight"), "fn": vec(f"{p}.ffn_norm.weight"),
                 "o": get(f"{p}.attn_output.weight"),
                 "hca": (get(f"{p}.hc_attn_fn.weight"), vec(f"{p}.hc_attn_base.weight"), vec(f"{p}.hc_attn_scale.weight")),
                 "hcf": (get(f"{p}.hc_ffn_fn.weight"), vec(f"{p}.hc_ffn_base.weight"), vec(f"{p}.hc_ffn_scale.weight")),
                 "lim_e": lim("swiglu_clamp_exp", i), "lim_s": lim("swiglu_clamp_shexp", i)}
            L["kda"] = (kv[i] if isinstance(kv, list) else kv) == 0
            if L["kda"]:
                for k, n in (("q", "attn_q"), ("k", "attn_k"), ("v", "attn_v"), ("fa", "ssm_f_a"),
                             ("fb", "ssm_f_b"), ("ga", "ssm_g_a"), ("gb", "ssm_g_b"), ("beta", "ssm_beta")):
                    L[k] = get(f"{p}.{n}.weight")
                L["conv"] = [vec(f"{p}.ssm_conv1d_{c}.weight").reshape(self.nh * self.hk, -1) for c in "qkv"]
                L["dt"], L["a"], L["norm"] = vec(f"{p}.ssm_dt.bias"), vec(f"{p}.ssm_a"), vec(f"{p}.ssm_norm.weight")
                L["hist"], L["S"] = [[], [], []], np.zeros((self.nh, self.hk, self.hk))
            else:
                L["qa"], L["qan"], L["qb"] = get(f"{p}.attn_q_a.weight"), vec(f"{p}.attn_q_a_norm.weight"), get(f"{p}.attn_q_b.weight")
                L["kva"], L["kvn"] = get(f"{p}.attn_kv_a_mqa.weight"), vec(f"{p}.attn_kv_a_norm.weight")
                L["kb"] = dequant(data, t[f"{p}.attn_k_b.weight"]).astype(np.float64).reshape(self.nh, self.rank, -1)
                L["vb"] = dequant(data, t[f"{p}.attn_v_b.weight"]).astype(np.float64).reshape(self.nh, -1, self.rank)
                L["keys"] = []
                if self.ihc:
                    L["sinks"], L["gate"] = vec(f"{p}.attn_sinks.weight"), get(f"{p}.attn_gate.weight")
                    L["pes"] = []
                if self.ihc and self.top_k and f"{p}.indexer.attn_q_b.weight" in t:
                    L["iqb"], L["ik"], L["ip"] = (get(f"{p}.indexer.{n}.weight") for n in ("attn_q_b", "attn_k", "proj"))
                    L["ikn"], L["iknb"] = vec(f"{p}.indexer.k_norm.weight"), vec(f"{p}.indexer.k_norm.bias")
                    L["ikeys"] = []
                elif f"{p}.indexer.attn_q_b.weight" in t:
                    L["iqb"], L["ik"], L["ip"] = (get(f"{p}.indexer.{n}.weight") for n in ("attn_q_b", "attn_k", "proj"))
                    L["ikn"], L["iknb"] = vec(f"{p}.indexer.k_norm.weight"), vec(f"{p}.indexer.k_norm.bias")
                    L["pg"] = get(f"{p}.indexer_compressor_gate.weight")
                    L["ape"] = vec(f"{p}.indexer_compressor_ape.weight").reshape(self.kpool, -1)
                    L["rows"], L["pools"] = [], []
            if i < self.lead:
                L["dense"] = [get(f"{p}.ffn_{n}.weight") for n in ("gate", "up", "down")]
            else:
                L["dense"] = None
                L["router"] = get(f"{p}.ffn_gate_inp.weight")
                L["probs_b"] = vec(f"{p}.exp_probs_b.bias") if f"{p}.exp_probs_b.bias" in t else None
                L["exps"] = [t[f"{p}.ffn_{n}_exps.weight"] for n in ("gate", "up", "down")]
                L["sh"] = [get(f"{p}.ffn_{n}_shexp.weight") for n in ("gate", "up", "down")]
            self.L.append(L)
        self.embed_t = t["token_embd.weight"]
        self.out_norm = vec("output_norm.weight")
        self.head = get("output.weight")
        self.cfg = {"eos_token_id": stop_ids(meta)}
        self.sel = None

    def rms(self, x, w=None):
        y = x / np.sqrt(np.mean(x * x) + self.eps)
        return y * w if w is not None else y

    @staticmethod
    def swiglu(gt, u, lim):
        if lim > 0.0:
            gt = np.minimum(gt, lim)
            u = np.clip(u, -lim, lim)
        return gt / (1.0 + np.exp(-gt)) * u

    def hc_pre(self, xs, maps):
        fn, base, sc = maps
        hc = self.hc
        m = fn @ self.rms(np.concatenate(xs))
        sig = lambda v: 1.0 / (1.0 + np.exp(-v))
        pre = sig(m[:hc] * sc[0] + base[:hc]) + self.heps
        post = self.mag * sig(m[hc:2 * hc] * sc[1] + base[hc:2 * hc])
        if self.ihc:
            return sum(pre[h] * xs[h] for h in range(hc)), post + self.heps, None
        c = (m[2 * hc:] * sc[2] + base[2 * hc:]).reshape(hc, hc)  # [src][dst]
        c = np.exp(c - c.max(axis=1, keepdims=True))
        c = c / c.sum(axis=1, keepdims=True) + self.heps
        c = c / (c.sum(axis=0, keepdims=True) + self.heps)
        for _ in range(1, self.iters):
            c = c / (c.sum(axis=1, keepdims=True) + self.heps)
            c = c / (c.sum(axis=0, keepdims=True) + self.heps)
        cur = sum(pre[h] * xs[h] for h in range(hc))
        return cur, post, c

    def hc_post(self, y, xs, post, c):
        if c is None:
            return [xs[d] + post[d] * y for d in range(self.hc)]
        return [post[d] * y + sum(c[s, d] * xs[s] for s in range(self.hc)) for d in range(self.hc)]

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
        x = (L["fb"] @ (L["fa"] @ h) + L["dt"]).reshape(nh, hk)
        if self.lb is not None:
            gate = self.lb / (1.0 + np.exp(x * L["a"][:, None]))
        else:
            gate = np.logaddexp(0.0, x) * L["a"][:, None]
        beta = 1.0 / (1.0 + np.exp(-(L["beta"] @ h)))
        z = L["gb"] @ (L["ga"] @ h)
        l2 = lambda v: v / np.sqrt(np.sum(v * v) + 1e-6)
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

    def pick(self, L, h, qr, n):
        ik = L["ik"] @ h
        ik = ik - ik.mean()
        L["rows"].append((ik / np.sqrt(np.mean(ik * ik) + self.ieps) * L["ikn"] + L["iknb"], L["pg"] @ h))
        kp = self.kpool
        if n % kp == 0:
            ks = np.array([r[0] for r in L["rows"][n - kp:]])
            lg = np.array([r[1] for r in L["rows"][n - kp:]]) + L["ape"]
            pr = np.exp(lg - lg.max(axis=0))
            pr = pr / pr.sum(axis=0)
            L["pools"].append((pr * ks).sum(axis=0))
        nv = len(L["pools"])
        out = []
        if nv:
            iq = (L["iqb"] @ qr).reshape(self.nih, -1)
            iw = (L["ip"] @ h) / np.sqrt(iq.size)
            sc = [np.sum(np.maximum(iq @ k, 0.0) * iw) for k in L["pools"]]
            for j in sorted(sorted(range(nv), key=lambda s: (-sc[s], s))[:self.top_k // kp]):
                out.extend(range(j * kp, (j + 1) * kp))
        if self.tail:
            out.extend(range(nv * kp, n))
        return out

    def mla(self, L, h):
        nh, rank = self.nh, self.rank
        qr = self.rms(L["qa"] @ h, L["qan"])
        q = (L["qb"] @ qr).reshape(nh, -1)
        c = self.rms(L["kva"] @ h, L["kvn"])
        L["keys"].append(c)
        n = len(L["keys"])
        if "iqb" in L:
            self.sel = self.pick(L, h, qr, n)
        keys = [L["keys"][s] for s in self.sel]
        out = []
        for hh in range(nh):
            qa = L["kb"][hh] @ q[hh]
            sc = np.array([(qa @ cc) * self.kq for cc in keys])
            e = np.exp(sc - sc.max())
            pr = e / e.sum()
            lat = sum(pr[j] * keys[j] for j in range(len(pr)))
            out.append(L["vb"][hh] @ lat)
        return L["o"] @ np.concatenate(out)

    def turn(self, x, pos):
        """Pairs (2i, 2i + 1) of the last `rot` features of each row of x turned by position pos."""
        out = x.copy()
        c, s = np.cos(pos * self.inv), np.sin(pos * self.inv)
        a, b = x[..., -self.rot::2], x[..., -self.rot + 1::2]
        out[..., -self.rot::2] = a * c - b * s
        out[..., -self.rot + 1::2] = b * c + a * s
        return out

    def hy_pick(self, L, h, qr, n):
        ik = L["ik"] @ h
        ik = ik - ik.mean()
        L["ikeys"].append(self.turn((ik / np.sqrt(np.mean(ik * ik) + self.ieps) * L["ikn"] + L["iknb"])[None], n - 1)[0])
        if n <= self.top_k:
            return None
        iq = self.turn((L["iqb"] @ qr).reshape(self.nih, -1), n - 1)
        iw = (L["ip"] @ h) / np.sqrt(iq.size)
        sc = [np.sum(np.maximum(iq @ k, 0.0) * iw) for k in L["ikeys"]]
        return sorted(sorted(range(n), key=lambda s: (-sc[s], s))[:self.top_k])

    def hy_mla(self, L, h):
        nh, rank = self.nh, self.rank
        qr = self.rms(L["qa"] @ h, L["qan"])
        q = (L["qb"] @ qr).reshape(nh, -1)
        n = len(L["keys"]) + 1
        q = self.turn(q, n - 1)
        kv = L["kva"] @ h
        L["keys"].append(self.rms(kv[:rank], L["kvn"]))
        L["pes"].append(self.turn(kv[rank:][None], n - 1)[0])
        if "iqb" in L:
            self.sel = self.hy_pick(L, h, qr, n)
        sel = self.sel if self.top_k and n > self.top_k and self.sel is not None else range(n)
        keys = [L["keys"][s] for s in sel]
        pes = [L["pes"][s] for s in sel]
        out = []
        for hh in range(nh):
            qa = L["kb"][hh] @ q[hh][:-self.rot]
            qp = q[hh][-self.rot:]
            sc = np.array([(qa @ cc + qp @ pp) * self.kq for cc, pp in zip(keys, pes)])
            mx = max(sc.max(), L["sinks"][hh])
            e = np.exp(sc - mx)
            pr = e / (e.sum() + np.exp(L["sinks"][hh] - mx))
            lat = sum(pr[j] * keys[j] for j in range(len(pr)))
            out.append(L["vb"][hh] @ lat)
        o = np.concatenate(out) / (1.0 + np.exp(-(L["gate"] @ h)))
        return L["o"] @ o

    def moe(self, L, h):
        lg = L["router"] @ h
        probs = 1.0 / (1.0 + np.exp(-lg))
        sel = probs + L["probs_b"] if L["probs_b"] is not None else probs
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
            h = self.rms(cur, L["an"])
            a = self.kda(L, h) if L["kda"] else self.hy_mla(L, h) if self.ihc else self.mla(L, h)
            xs = self.hc_post(a, xs, post, c)
            cur, post, c = self.hc_pre(xs, L["hcf"])
            h2 = self.rms(cur, L["fn"])
            if L["dense"] is not None:
                gt, u, dn = L["dense"]
                f = dn @ self.swiglu(gt @ h2, u @ h2, L["lim_s"])
            else:
                f = self.moe(L, h2)
            xs = self.hc_post(f, xs, post, c)
        if self.ihc:
            fn, base, sc = self.hhead
            w = 1.0 / (1.0 + np.exp(-((fn @ self.rms(np.concatenate(xs))) * sc[0] + base))) + self.heps
            return self.head @ self.rms(sum(w[h] * xs[h] for h in range(self.hc)), self.out_norm)
        return self.head @ self.rms(sum(xs) / self.hc, self.out_norm)
