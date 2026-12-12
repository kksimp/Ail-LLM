"""DeepSeek V4.1 (deepseek41) in float64, as llama.cpp's graph computes it (src/models/deepseek41.cpp,
DeepSeek's inference/model.py and engram.py). The reference for src/llm/ds41.ail.

DeepSeek V4's streams (ds4_ref.py, mHC), but each sublayer reads the streams with the read weights
the sublayer before computed: the attention of layer i with the MLP's of layer i - 1 (stream 0 at
layer 0), the MLP with its own layer's attention's, the output norm with the last MLP's. No
output read (`output_hc_*`).

Attention: the query `attn_q_b(rms(attn_q_a x) q_a_norm)` (no norm a head), the key
`rms(attn_kv x) kv_a_norm`, both turned in pairs on their last `rope.dimension_count` features; each
head attends, with its sink logit, over the last `sliding_window` keys and, on a layer whose
`attention.compress_ratios` entry r (1 or 2) is not 0, over compressed rows of the latest
`attention.kv_source_layers` layer at or before it. A source layer makes block j of r positions:
feature by feature the softmax over its members of `attn_compressor_gate x` (0 for r = 1) times their
`attn_compressor_kv x`, RMS-normed by `attn_compressor_norm`; its indexer key `rms(indexer.attn_k
comp) k_norm`; both turned at `j r`. A block counts once complete. Which rows: the
`attention.indexer.top_k` the latest `attention.indexer.source_layers` layer scores best,
`sum_h relu(iq_h . ik_j) iw_h` (`iq = indexer.attn_q_b` of the layer's q latent turned at the
position, `iw = indexer.proj x / sqrt(heads * key_length)`). The candidate source layer also keeps
the `candidate_top_k_blocks` blocks of `candidate_block_size` rows whose best row scores highest (the
block of the newest row always), and index sources after it score only rows inside those blocks.
Compressed layers turn by `compress_rope_freq_base` with YaRN (magnitude cancelled), the others by
`rope.freq_base`. The output is turned back, then `attn_output_a` by groups and `attn_output_b`.

Engram, before each `ple.layers` layer: the token and the `ngram_size - 1` before it (through
`engram.token_map`; the pad id from the first missing or unmapped one on) hash to rows of
`per_layer_token_embd`; `engram_kv` of them gives a key per stream and a value; stream i adds
`value * sigmoid(sign(d) sqrt(max(|d|, 1e-6)))`, `d = sum(rms(stream_i) rms(key_i) gate_i) /
sqrt(dim)`.

Experts as DeepSeek V4's (sqrt softplus, selection bias, limits clamping the gate first)."""
import numpy as np

from ds4_ref import Ds4Model, f16
from gguf_ref import dequant, read_gguf, dequant_rows, stop_ids


class Ds41Model(Ds4Model):
    def __init__(self, path, kv16=False):
        from gguf_ref import GModel
        data, meta, t = read_gguf(path)
        self.data, self.t, self.kv16 = data, t, kv16
        arch = meta["general.architecture"]
        g = lambda k, d=None: meta.get(f"{arch}.{k}", d)
        get = lambda name: GModel.cached(path, data, t[name]).astype(np.float64)
        vec = lambda name: dequant(data, t[name]).astype(np.float64).reshape(-1)
        self.n_layers = g("block_count") - g("nextn_predict_layers", 0)
        self.dim, self.nh = g("embedding_length"), g("attention.head_count")
        self.hd = g("attention.key_length")
        self.eps = g("attention.layer_norm_rms_epsilon")
        self.rd = g("rope.dimension_count")
        self.win = g("attention.sliding_window")
        self.ratios = g("attention.compress_ratios")[:self.n_layers]
        self.groups, self.orank = g("attention.output_group_count"), g("attention.output_lora_rank")
        self.nih, self.ihd = g("attention.indexer.head_count"), g("attention.indexer.key_length")
        self.top = g("attention.indexer.top_k")
        self.hc, self.iters = g("hyper_connection.count"), g("hyper_connection.sinkhorn_iterations")
        self.heps = float(g("hyper_connection.epsilon"))
        self.used = g("expert_used_count")
        self.norm_w = bool(g("expert_weights_norm", False)) and self.used > 1
        self.scale = g("expert_weights_scale", 0.0)
        kvs, ixs = list(g("attention.kv_source_layers")), list(g("attention.indexer.source_layers"))
        self.cand = g("attention.indexer.candidate_source_layer", -1)
        self.cblocks = g("attention.indexer.candidate_top_k_blocks", 0)
        self.cbs = g("attention.indexer.candidate_block_size", 0)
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
        last_kv = last_ix = -1
        for i in range(self.n_layers):
            p = f"blk.{i}"
            r = self.ratios[i]
            last_kv = i if i in kvs else last_kv
            last_ix = i if i in ixs else last_ix
            L = {"an": vec(f"{p}.attn_norm.weight"), "fn": vec(f"{p}.ffn_norm.weight"),
                 "hca": (get(f"{p}.hc_attn_fn.weight"), vec(f"{p}.hc_attn_base.weight"), vec(f"{p}.hc_attn_scale.weight")),
                 "hcf": (get(f"{p}.hc_ffn_fn.weight"), vec(f"{p}.hc_ffn_base.weight"), vec(f"{p}.hc_ffn_scale.weight")),
                 "sinks": vec(f"{p}.attn_sinks.weight"),
                 "qa": get(f"{p}.attn_q_a.weight"), "qan": vec(f"{p}.attn_q_a_norm.weight"),
                 "qb": get(f"{p}.attn_q_b.weight"),
                 "kv": get(f"{p}.attn_kv.weight"), "kvn": vec(f"{p}.attn_kv_a_norm.weight"),
                 "oa": get(f"{p}.attn_output_a.weight"), "ob": get(f"{p}.attn_output_b.weight"),
                 "r": r, "inv": self.inv_comp if r else self.inv_main, "i": i,
                 "src": last_kv if r else -1, "tsrc": last_ix if r else -1,
                 "raw": [], "lim_e": lim("swiglu_clamp_exp", i), "lim_s": lim("swiglu_clamp_shexp", i)}
            if r and last_kv == i:
                L["ckv"] = get(f"{p}.attn_compressor_kv.weight")
                L["cg"] = get(f"{p}.attn_compressor_gate.weight") if r > 1 else None
                L["cn"] = vec(f"{p}.attn_compressor_norm.weight")
                L["ik"], L["ikn"] = get(f"{p}.indexer.attn_k.weight"), vec(f"{p}.indexer.k_norm.weight")
                L["state"], L["rows"] = [], []
            if r and last_ix == i:
                L["iqb"], L["ip"] = get(f"{p}.indexer.attn_q_b.weight"), get(f"{p}.indexer.proj.weight")
            if i in self.e_layers:
                L["e"] = self.e_layers.index(i)
                L["ekv"] = get(f"{p}.engram_kv.weight")
                L["egate"] = vec(f"{p}.engram_gate.weight").reshape(self.hc, -1)
            L["router"] = get(f"{p}.ffn_gate_inp.weight")
            L["probs_b"] = vec(f"{p}.exp_probs_b.bias")
            L["exps"] = [t[f"{p}.ffn_{n}_exps.weight"] for n in ("gate", "up", "down")]
            L["sh"] = [get(f"{p}.ffn_{n}_shexp.weight") for n in ("gate", "up", "down")]
            self.L.append(L)
        self.embed_t = t["token_embd.weight"]
        self.out_norm = vec("output_norm.weight")
        self.head = get("output.weight")
        self.cfg = {"eos_token_id": stop_ids(meta)}

    def rms_eps(self, x, w=None):
        return self.rms(x, w)

    def hc_mix(self, xs, maps):
        """The read weights, write weights and mix of streams xs (ds4_ref.py `hc_pre`)."""
        fn, base, sc = maps
        hc = self.hc
        m = fn @ self.rms(np.concatenate(xs))
        sig = lambda v: 1.0 / (1.0 + np.exp(-v))
        pre = sig(m[:hc] * sc[0] + base[:hc]) + self.heps
        post = 2.0 * sig(m[hc:2 * hc] * sc[1] + base[hc:2 * hc])
        c = (m[2 * hc:] * sc[2] + base[2 * hc:]).reshape(hc, hc)
        c = np.exp(c - c.max(axis=1, keepdims=True))
        c = c / c.sum(axis=1, keepdims=True) + self.heps
        c = c / (c.sum(axis=0, keepdims=True) + self.heps)
        for _ in range(1, self.iters):
            c = c / (c.sum(axis=1, keepdims=True) + self.heps)
            c = c / (c.sum(axis=0, keepdims=True) + self.heps)
        return pre, post, c

    def engram(self, L, xs, pos):
        e, ng, nh, nc = L["e"], self.ngram, self.nhpg, self.ncol
        cid = lambda tk: self.tmap[tk] if 0 <= tk < len(self.tmap) else -1
        c = cid(self.toks[pos])
        blocked = c < 0
        toks = [self.pad if blocked else c]
        for s in range(1, ng):
            c = cid(self.toks[pos - s]) if pos - s >= 0 else -1
            blocked = blocked or c < 0
            toks.append(self.pad if blocked else c)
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
        rows = np.concatenate([dequant_rows(self.data, self.etab, r, r + 1).astype(np.float64).reshape(-1) for r in ids])
        kv = (L["ekv"] @ rows).reshape(self.hc + 1, -1)
        out = []
        for h in range(self.hc):
            d = np.sum(self.rms(xs[h]) * self.rms(kv[h]) * L["egate"][h]) / np.sqrt(self.dim)
            gt = 1.0 / (1.0 + np.exp(-np.copysign(np.sqrt(max(abs(d), 1e-6)), d)))
            out.append(xs[h] + kv[self.hc] * gt)
        return out

    def comp_rows(self, L, h, pos):
        """A source layer's compressor state at pos; the block's row when pos completes one."""
        r = L["r"]
        L["state"].append((L["ckv"] @ h, L["cg"] @ h if L["cg"] is not None else np.zeros(self.hd)))
        if (pos + 1) % r:
            return
        j = pos // r
        kv = np.array([s[0] for s in L["state"][j * r:]])
        sc = np.array([s[1] for s in L["state"][j * r:]])
        pr = np.exp(sc - sc.max(axis=0))
        pr = pr / pr.sum(axis=0)
        comp = self.rms((pr * kv).sum(axis=0), L["cn"])
        ik = self.rms(L["ik"] @ comp, L["ikn"])
        comp = self.turn(comp, j * r, self.inv_comp)
        ik = self.turn(ik, j * r, self.inv_comp)
        L["rows"].append((f16(comp), f16(ik)) if self.kv16 else (comp, ik))

    def pick(self, L, S, h, qr, pos):
        """The rows of source S that layer L's indexer picks at pos (and the candidate blocks)."""
        rows = S["rows"]
        nv = len(rows)
        iq = self.turn((L["iqb"] @ qr).reshape(self.nih, self.ihd), pos, self.inv_comp)
        iw = (L["ip"] @ h) / np.sqrt(self.nih * self.ihd)
        sc = np.array([np.sum(np.maximum(iq @ rw[1], 0.0) * iw) for rw in rows])
        i = L["i"]
        if self.cand == i:
            bs = self.cbs
            nb = (nv + bs - 1) // bs
            bmax = [sc[b * bs:(b + 1) * bs].max() for b in range(nb)]
            bmax[nb - 1] += 1e30
            self.cand_sel = set(sorted(range(nb), key=lambda b: (-bmax[b], b))[:self.cblocks])
        elif 0 <= self.cand < i and self.cand_sel is not None:
            sc = np.array([sc[j] if j // self.cbs in self.cand_sel else -np.inf for j in range(nv)])
        order = sorted(range(nv), key=lambda j: (-sc[j], j))[:self.top]
        return sorted(j for j in order if sc[j] > -np.inf)

    def attn(self, L, h, pos):
        nh, hd = self.nh, self.hd
        qr = self.rms(L["qa"] @ h, L["qan"])
        q = self.turn((L["qb"] @ qr).reshape(nh, hd), pos, L["inv"])
        k = self.turn(self.rms(L["kv"] @ h, L["kvn"]), pos, L["inv"])
        L["raw"].append(f16(k) if self.kv16 else k)
        keys = L["raw"][max(0, pos + 1 - self.win):]
        r = L["r"]
        if r:
            S = self.L[L["src"]]
            if S is L:
                self.comp_rows(L, h, pos)
            if S["rows"]:
                if L["tsrc"] == L["i"]:
                    self.picks[L["i"]] = self.pick(L, S, h, qr, pos)
                keys = keys + [S["rows"][j][0] for j in self.picks[L["tsrc"]]]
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

    def step(self, tok, pos):
        self.toks.append(tok)
        self.picks = {}
        self.cand_sel = None
        x = dequant_rows(self.data, self.embed_t, tok, tok + 1).astype(np.float64).reshape(-1)
        xs = [x.copy() for _ in range(self.hc)]
        pre_prev = None
        read = lambda w: sum(w[h] * xs[h] for h in range(self.hc))
        for L in self.L:
            if "e" in L:
                xs = self.engram(L, xs, pos)
            apre, post, c = self.hc_mix(xs, L["hca"])
            cur = xs[0] if pre_prev is None else read(pre_prev)
            xs = self.hc_post(self.attn(L, self.rms(cur, L["an"]), pos), xs, post, c)
            fpre, post, c = self.hc_mix(xs, L["hcf"])
            pre_prev = fpre
            xs = self.hc_post(self.moe(L, self.rms(read(apre), L["fn"]), tok), xs, post, c)
        return self.head @ self.rms(read(pre_prev), self.out_norm)
