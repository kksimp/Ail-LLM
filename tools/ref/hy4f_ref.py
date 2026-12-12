"""Hy4-Flash (hy_v4_flash) in float64, as llama.cpp's graph computes it (src/models/hy-v4-flash.cpp).
The reference for src/llm/hy4f.ail.

Hy4's independent streams (iHC, g5n_ref.py): before each attention and MLP, `hc_*_fn` of the
streams' RMS norm gives read weights `sigmoid + eps` and write weights `magnitude * sigmoid + eps`;
stream i becomes `stream_i + post_i * out`; the output norm reads the streams weighted by
`sigmoid(output_hc_fn . rms(streams) * scale + base) + eps`.

Attention is DeepSeek 2's absorbed latent attention (the last `rope.dimension_count` query and key
features turned in pairs) with a sink logit a head, the output times `sigmoid(attn_gate x)`, through
`attn_output`, then RMS-normed by `post_attention_norm`. Window layers
(`attention.sliding_window_pattern`) read the last `sliding_window` positions and turn by
`rope.freq_base_swa`; the others turn by `rope.freq_base` and, past `top_k` positions, read the
pools their indexer picks: each position's indexer key `rms(indexer.attn_k x) k_norm` gives a value
and a gate (`indexer_compressor_value`, `_gate` of the key, kept in the cache's precision); pool j
(positions `j kpool ..`) is complete before the position's own pool, its key feature by feature the
softmax over its members of gate plus `indexer_compressor_ape[member]` times their values,
RMS-normed by `indexer_compressor_norm` and turned (its last `rope.dimension_count` features, in
pairs) at `j kpool`. The `top_k / kpool - 1` best pools by `sum_h relu(iq_h . key_j) iw_h` (`iq`
`indexer.attn_q_b` of the normed q latent turned at the position, `iw = indexer.proj x /
sqrt(heads * key_length)`) and the position's own pool are what attention reads.

The first `leading_dense_block_count` MLPs are dense SwiGLUs; the others sigmoid-routed experts
with a selection bias in the latent width (`ffn_routed_down` of the input, the weighted sum
through `ffn_routed_up`; every routed SwiGLU limit clamps the gate first) plus a shared expert on
the input. The MLP's output is RMS-normed by `post_ffw_norm`.

Engram, before the attention of each `ple.layers` layer: the token and the `ple.ngram_size - 1`
before it (through `engram.token_map`, the pad id before the first) hash, n-gram by n-gram, to
`heads_per_ngram` rows each of `per_layer_token_embd` (`rolling ^= tok * multiplier`, row `rolling
% size + offset`, uint64); each row RMS-normed (epsilon 2^-23) times its `engram_lookup_norm`;
`engram_kv` of them plus `engram_kv_b` gives a key per stream and a value; stream i adds
`rms(value) pre_gamma * (sigmoid(sign(d) sqrt(max(|d|, 1e-6))) + hc_scale_i)`,
`d = sum(rms(stream_i) rms(key_i) gate_i) / sqrt(dim)`."""
import numpy as np

from gguf_ref import dequant, dequant_rows, read_gguf, stop_ids

EEPS = 1.1920929e-07


def f16(x):
    return np.asarray(x, dtype=np.float64).astype(np.float16).astype(np.float64)


class Hy4fModel:
    def __init__(self, path, kv16=False):
        from gguf_ref import GModel
        data, meta, t = read_gguf(path)
        self.data, self.t, self.kv16 = data, t, kv16
        arch = meta["general.architecture"]
        g = lambda k, d=None: meta.get(f"{arch}.{k}", d)
        get = lambda name: GModel.cached(path, data, t[name]).astype(np.float64)
        vec = lambda name: dequant(data, t[name]).astype(np.float64).reshape(-1)
        per = lambda v, i: v[i] if isinstance(v, list) else v
        self.n_layers = g("block_count") - g("nextn_predict_layers", 0)
        self.dim = g("embedding_length")
        self.eps = g("attention.layer_norm_rms_epsilon")
        self.rank = g("attention.kv_lora_rank")
        self.kq = 1.0 / np.sqrt(g("attention.key_length_mla"))
        self.lead = g("leading_dense_block_count", 0)
        self.used = g("expert_used_count")
        self.norm_w = bool(g("expert_weights_norm", False))
        self.scale = g("expert_weights_scale", 0.0)
        self.top_k = g("attention.indexer.top_k")
        self.nih = g("attention.indexer.head_count")
        self.ihd = g("attention.indexer.key_length")
        self.kpool = g("attention.indexer.kpool")
        self.tail = bool(g("attention.indexer.kpool_select_tail", False))
        self.win = g("attention.sliding_window")
        self.hc = g("hyper_connection.count")
        self.heps = float(g("hyper_connection.epsilon"))
        self.mag = float(g("hyper_connection.magnitude", 2.0))
        self.rot = g("rope.dimension_count")
        ex = np.arange(0, self.rot, 2, dtype=np.float64) / self.rot
        self.inv_full = g("rope.freq_base", 10000.0) ** (-ex)
        self.inv_swa = g("rope.freq_base_swa", g("rope.freq_base", 10000.0)) ** (-ex)
        swa = g("attention.sliding_window_pattern")
        types = g("attention.indexer.types")
        heads = g("attention.head_count")
        self.hhead = (get("output_hc_fn.weight"), vec("output_hc_base.weight"), vec("output_hc_scale.weight"))
        lim = lambda k, i: per(g(k, 0.0), i)
        # Engram.
        self.e_layers = list(g("ple.layers", []) or [])
        if self.e_layers:
            self.ngram, self.nhpg = g("ple.ngram_size"), g("ple.heads_per_ngram")
            self.ncol = (self.ngram - 1) * self.nhpg
            self.mult = [int(v) for v in g("ple.layer_multipliers")]
            self.offs = [int(v) for v in g("ple.head_offsets")]
            self.primes = [int(v) for v in g("ple.head_vocab_sizes")]
            self.tmap = [int(v) for v in g("engram.token_map")]
            self.pad = self.tmap[g("engram.pad_token_id")]
            self.etab = t["per_layer_token_embd.weight"]
        self.toks = []
        self.L = []
        for i in range(self.n_layers):
            p = f"blk.{i}"
            nh = per(heads, i)
            L = {"an": vec(f"{p}.attn_norm.weight"), "fn": vec(f"{p}.ffn_norm.weight"),
                 "o": get(f"{p}.attn_output.weight"), "nh": nh,
                 "p1": vec(f"{p}.post_attention_norm.weight"), "p2": vec(f"{p}.post_ffw_norm.weight"),
                 "hca": (get(f"{p}.hc_attn_fn.weight"), vec(f"{p}.hc_attn_base.weight"), vec(f"{p}.hc_attn_scale.weight")),
                 "hcf": (get(f"{p}.hc_ffn_fn.weight"), vec(f"{p}.hc_ffn_base.weight"), vec(f"{p}.hc_ffn_scale.weight")),
                 "lim_e": lim("swiglu_clamp_exp", i), "lim_s": lim("swiglu_clamp_shexp", i),
                 "swa": bool(per(swa, i)), "keys": [], "pes": []}
            L["inv"] = self.inv_swa if L["swa"] else self.inv_full
            L["qa"], L["qan"], L["qb"] = get(f"{p}.attn_q_a.weight"), vec(f"{p}.attn_q_a_norm.weight"), get(f"{p}.attn_q_b.weight")
            L["kva"], L["kvn"] = get(f"{p}.attn_kv_a_mqa.weight"), vec(f"{p}.attn_kv_a_norm.weight")
            L["kb"] = dequant(data, t[f"{p}.attn_k_b.weight"]).astype(np.float64).reshape(nh, self.rank, -1)
            L["vb"] = dequant(data, t[f"{p}.attn_v_b.weight"]).astype(np.float64).reshape(nh, -1, self.rank)
            L["sinks"], L["gate"] = vec(f"{p}.attn_sinks.weight"), get(f"{p}.attn_gate.weight")
            if types is not None and per(types, i) and f"{p}.indexer.attn_q_b.weight" in t:
                L["iqb"], L["ik"], L["ip"] = (get(f"{p}.indexer.{n}.weight") for n in ("attn_q_b", "attn_k", "proj"))
                L["ikn"] = vec(f"{p}.indexer.k_norm.weight")
                L["pv"], L["pg"] = get(f"{p}.indexer_compressor_value.weight"), get(f"{p}.indexer_compressor_gate.weight")
                L["ape"] = vec(f"{p}.indexer_compressor_ape.weight").reshape(self.kpool, -1)
                L["pn"] = vec(f"{p}.indexer_compressor_norm.weight")
                L["rows"] = []
            if i in self.e_layers:
                e = self.e_layers.index(i)
                L["e"] = e
                L["ekv"], L["ekvb"] = get(f"{p}.engram_kv.weight"), vec(f"{p}.engram_kv_b.weight").reshape(self.hc + 1, -1)
                L["egate"] = vec(f"{p}.engram_gate.weight").reshape(self.hc, -1)
                L["elnorm"] = vec(f"{p}.engram_lookup_norm.weight").reshape(self.ncol, -1)
                L["egamma"] = vec(f"{p}.engram_pre_gamma.weight")
                L["ehsc"] = vec(f"{p}.engram_hc_scale.weight").reshape(self.hc, -1)
            if i < self.lead:
                L["dense"] = [get(f"{p}.ffn_{n}.weight") for n in ("gate", "up", "down")]
            else:
                L["dense"] = None
                L["router"] = get(f"{p}.ffn_gate_inp.weight")
                L["probs_b"] = vec(f"{p}.exp_probs_b.bias") if f"{p}.exp_probs_b.bias" in t else None
                L["exps"] = [t[f"{p}.ffn_{n}_exps.weight"] for n in ("gate", "up", "down")]
                L["lat"] = [get(f"{p}.ffn_routed_{n}.weight") for n in ("down", "up")] if f"{p}.ffn_routed_down.weight" in t else None
                L["sh"] = [get(f"{p}.ffn_{n}_shexp.weight") for n in ("gate", "up", "down")]
            self.L.append(L)
        self.embed_t = t["token_embd.weight"]
        self.out_norm = vec("output_norm.weight")
        self.head = get("output.weight")
        self.cfg = {"eos_token_id": stop_ids(meta)}

    def rms(self, x, w=None, eps=None):
        y = x / np.sqrt(np.mean(x * x) + (self.eps if eps is None else eps))
        return y * w if w is not None else y

    @staticmethod
    def swiglu(gt, u, lim):
        if lim > 0.0:
            gt = np.minimum(gt, lim)
            u = np.clip(u, -lim, lim)
        return gt / (1.0 + np.exp(-gt)) * u

    def turn(self, x, pos, inv):
        """Pairs (2i, 2i + 1) of the last `rot` features of each row of x turned by position pos."""
        out = x.copy()
        c, s = np.cos(pos * inv), np.sin(pos * inv)
        a, b = x[..., -self.rot::2], x[..., -self.rot + 1::2]
        out[..., -self.rot::2] = a * c - b * s
        out[..., -self.rot + 1::2] = b * c + a * s
        return out

    def hc_pre(self, xs, maps):
        fn, base, sc = maps
        hc = self.hc
        m = fn @ self.rms(np.concatenate(xs))
        sig = lambda v: 1.0 / (1.0 + np.exp(-v))
        pre = sig(m[:hc] * sc[0] + base[:hc]) + self.heps
        post = self.mag * sig(m[hc:2 * hc] * sc[1] + base[hc:2 * hc]) + self.heps
        return sum(pre[h] * xs[h] for h in range(hc)), post

    def hc_post(self, y, xs, post):
        return [xs[d] + post[d] * y for d in range(self.hc)]

    def engram(self, L, xs, pos):
        e, ng, nh, nc = L["e"], self.ngram, self.nhpg, self.ncol
        cid = lambda tk: self.tmap[tk] if 0 <= tk < len(self.tmap) else -1
        c = cid(self.toks[pos])
        dead = c < 0
        toks = [self.pad if dead else c]
        for s in range(1, ng):
            c2 = cid(self.toks[pos - s]) if pos - s >= 0 else -1
            toks.append(self.pad if c2 < 0 else c2)
        mult = self.mult[e * ng:(e + 1) * ng]
        primes = self.primes[e * nc:(e + 1) * nc]
        offs = self.offs[e * nc:(e + 1) * nc]
        M = (1 << 64) - 1
        rolling = (toks[0] * mult[0]) & M
        ids = []
        for o in range(1, ng):
            rolling ^= (toks[o] * mult[o]) & M
            for h in range(nh):
                col = (o - 1) * nh + h
                ids.append(rolling % primes[col] + offs[col])
        if dead:
            return xs
        rows = np.concatenate([self.rms(dequant_rows(self.data, self.etab, r, r + 1).astype(np.float64).reshape(-1), L["elnorm"][j], EEPS)
                               for j, r in enumerate(ids)])
        kv = (L["ekv"] @ rows).reshape(self.hc + 1, -1) + L["ekvb"]
        sig = self.rms(kv[self.hc], L["egamma"], EEPS)
        out = []
        for h in range(self.hc):
            d = np.sum(self.rms(xs[h], None, EEPS) * self.rms(kv[h], None, EEPS) * L["egate"][h]) / np.sqrt(self.dim)
            gt = 1.0 / (1.0 + np.exp(-(np.copysign(np.sqrt(max(abs(d), 1e-6)), d) if d != 0 else np.sqrt(1e-6))))
            out.append(xs[h] + sig * (gt + L["ehsc"][h]))
        return out

    def pick(self, L, h, qr, pos):
        """The positions a full layer reads at pos (None for all)."""
        kp = self.kpool
        ik = self.rms(L["ik"] @ h, L["ikn"])
        row = (L["pv"] @ ik, L["pg"] @ ik)
        L["rows"].append(tuple(f16(r) for r in row) if self.kv16 else row)
        group = pos // kp
        ntop = self.top_k // kp - (1 if self.tail else 0)
        if group <= ntop:
            return None
        keys = []
        for j in range(group):
            rows = L["rows"][j * kp:(j + 1) * kp]
            v = np.array([r[0] for r in rows])
            lg = np.array([r[1] for r in rows]) + L["ape"]
            pr = np.exp(lg - lg.max(axis=0))
            pr = pr / pr.sum(axis=0)
            key = self.rms((pr * v).sum(axis=0), L["pn"])
            keys.append(self.turn(key[None], j * kp, L["inv"])[0])
        iq = self.turn((L["iqb"] @ qr).reshape(self.nih, -1), pos, L["inv"])
        iw = (L["ip"] @ h) / np.sqrt(self.nih * self.ihd)
        sc = [np.sum(np.maximum(iq @ k, 0.0) * iw) for k in keys]
        top = sorted(sorted(range(group), key=lambda s: (-sc[s], s))[:ntop])
        sel = [t for j in top for t in range(j * kp, (j + 1) * kp)]
        return sel + list(range(group * kp, pos + 1))

    def attn(self, L, h, pos):
        nh, rank = L["nh"], self.rank
        qr = self.rms(L["qa"] @ h, L["qan"])
        q = self.turn((L["qb"] @ qr).reshape(nh, -1), pos, L["inv"])
        kv = L["kva"] @ h
        k0, pe = self.rms(kv[:rank], L["kvn"]), self.turn(kv[rank:][None], pos, L["inv"])[0]
        L["keys"].append(f16(k0) if self.kv16 else k0)
        L["pes"].append(f16(pe) if self.kv16 else pe)
        if L["swa"]:
            sel = range(max(0, pos + 1 - self.win), pos + 1)
        else:
            sel = self.pick(L, h, qr, pos) if "iqb" in L else None
            sel = range(pos + 1) if sel is None else sel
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
        return self.rms(L["o"] @ o, L["p1"])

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
        x = L["lat"][0] @ h if L["lat"] else h
        out = np.zeros(len(x))
        for j, e in enumerate(ids):
            wg, wu, wd = (self.expert(info, e) for info in L["exps"])
            out += w[j] * (wd @ self.swiglu(wg @ x, wu @ x, L["lim_e"]))
        if L["lat"]:
            out = L["lat"][1] @ out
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
        self.toks.append(tok)
        x = dequant_rows(self.data, self.embed_t, tok, tok + 1).astype(np.float64).reshape(-1)
        xs = [x.copy() for _ in range(self.hc)]
        for L in self.L:
            if "e" in L:
                xs = self.engram(L, xs, pos)
            cur, post = self.hc_pre(xs, L["hca"])
            xs = self.hc_post(self.attn(L, self.rms(cur, L["an"]), pos), xs, post)
            cur, post = self.hc_pre(xs, L["hcf"])
            h2 = self.rms(cur, L["fn"])
            if L["dense"] is not None:
                gt, u, dn = L["dense"]
                f = dn @ self.swiglu(gt @ h2, u @ h2, 0.0)
            else:
                f = self.moe(L, h2)
            xs = self.hc_post(self.rms(f, L["p2"]), xs, post)
        fn, base, sc = self.hhead
        w = 1.0 / (1.0 + np.exp(-((fn @ self.rms(np.concatenate(xs))) * sc[0] + base))) + self.heps
        return self.head @ self.rms(sum(w[h] * xs[h] for h in range(self.hc)), self.out_norm)
