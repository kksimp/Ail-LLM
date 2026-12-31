"""Dory 2.0's decoder in float64, as llama.cpp's dory2 graph computes it (src/models/dory2.cpp):
layers of one sublayer (`layer_pattern`), the middle ones run `num_loops` times under a condition a
loop. The reference for src/llm/dory2.ail."""
import numpy as np

from gguf_ref import dequant, dequant_rows, read_gguf, stop_ids


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sig(x)


class DoryModel:
    def __init__(self, path):
        self.data, self.meta, self.t = read_gguf(path)
        self.cfg = {"eos_token_id": stop_ids(self.meta)}
        g = self.g = lambda k: self.meta[f"dory2.{k}"]
        self.eps = g("attention.layer_norm_rms_epsilon")
        self.nin, self.nrec, self.nout, self.loops = (
            g(k) for k in ("input_layer_count", "recurrent_layer_count", "output_layer_count", "num_loops"))
        self.W = {k: dequant(self.data, self.t[k]).astype(np.float64) for k in self.t if k != "token_embd.weight"}
        half = g("loop_conditioning.hidden_size") // 2
        freq = np.exp(-np.log(100.0) / half * np.arange(half))
        wave = lambda v: np.concatenate([np.cos(freq * 100.0 * v), np.sin(freq * 100.0 * v)])
        most = g("loop_conditioning.max_loops")
        budget = wave(min(self.loops, most) / most)
        self.cond = [self.lin("loop_cond_down", silu(self.lin("loop_cond_up", np.concatenate([wave((k + 1) / self.loops), budget]))))
                     for k in range(self.loops)]
        self.st = {}

    def lin(self, name, x):
        y = self.W[f"{name}.weight"] @ x
        return y + self.W[f"{name}.bias"] if f"{name}.bias" in self.W else y

    def rms(self, x, w):
        return x / np.sqrt(np.mean(x * x) + self.eps) * w

    def gdp(self, p, st, x):
        hk, hv, d, m = (self.g(f"ssm.{k}") for k in ("group_count", "time_step_rank", "state_size", "householder_count"))
        inner = self.g("ssm.inner_size")
        n = inner // hv
        w = self.W[f"{p}.ssm_conv1d.weight"]
        st.setdefault("x", []).append(np.concatenate([self.lin(f"{p}.attn_{k}", x) for k in "vkq"]))
        past = st["x"][-w.shape[1]:]
        c = silu(sum(w[:, w.shape[1] - len(past) + j] * y for j, y in enumerate(past)))
        unit = lambda y: y / np.sqrt((y * y).sum(axis=-1, keepdims=True) + 1e-6)
        val = c[:m * inner].reshape(m, hv, n)
        k = np.repeat(unit(c[m * inner:m * (inner + hk * d)].reshape(m, hk, d)), hv // hk, axis=1)
        q = np.repeat(unit(c[m * (inner + hk * d):].reshape(hk, d)), hv // hk, axis=0)
        beta = sig(self.lin(f"{p}.ssm_beta", x)).reshape(m, hv)
        dec = np.logaddexp(0.0, self.lin(f"{p}.ssm_alpha", x) + self.W[f"{p}.ssm_dt.bias"]) * self.W[f"{p}.ssm_a"]
        S = st.get("S", np.zeros((hv, n, d))) * np.exp(dec)[:, None, None]
        for j in range(m):
            err = (val[j] - np.einsum("hvd,hd->hv", S, k[j])) * beta[j][:, None]
            S = S + err[:, :, None] * k[j][:, None, :]
        st["S"] = S
        o = np.einsum("hvd,hd->hv", S, q).reshape(-1) / np.sqrt(d) * silu(self.lin(f"{p}.attn_gate", x))
        o = o.reshape(hk, -1)
        o = o / np.sqrt(np.mean(o * o, axis=1, keepdims=True) + self.eps)
        return self.lin(f"{p}.ssm_out", o.reshape(-1) * self.W[f"{p}.ssm_norm.weight"])

    def att(self, p, st, pos, x):
        nh, nk, hd = (self.g(f"attention.{k}") for k in ("head_count", "head_count_kv", "key_length"))
        for k in "kv":
            del st.setdefault(k, [])[pos:]
            st[k].append(self.lin(f"{p}.attn_{k}", x).reshape(nk, hd))
        K, V = (np.repeat(np.stack(st[k]), nh // nk, axis=1) for k in "kv")
        a = np.einsum("hd,phd->hp", self.lin(f"{p}.attn_q", x).reshape(nh, hd), K) / np.sqrt(hd)
        w = np.exp(a - a.max(axis=1, keepdims=True))
        return self.lin(f"{p}.attn_output", np.einsum("hp,phd->hd", w / w.sum(axis=1, keepdims=True), V).reshape(-1))

    def layer(self, i, k, x, c, pos):
        p, kind = f"blk.{i}", self.g("layer_pattern")[i]
        h = self.rms(x, self.W[f"{p}.attn_norm.weight"])
        if c is not None:
            h = h * (1.0 + self.lin(f"{p}.loop_gamma", c)) + self.lin(f"{p}.loop_beta", c)
            if f"{p}.loop_adapter_down.weight" in self.W:
                h = h + self.lin(f"{p}.loop_adapter_up", self.lin(f"{p}.loop_adapter_down", h) * self.lin(f"{p}.loop_adapter_gate", c))
        share = kind == "*" and self.g("recurrent_kv_cache_mode") == "last_loop"
        st = self.st.setdefault((i, 0 if share else k), {})
        if kind == "-":
            y = self.lin(f"{p}.ffn_down", np.maximum(self.lin(f"{p}.ffn_up", h), 0.0) ** 2)
        else:
            y = self.att(p, st, pos, h) if kind == "*" else self.gdp(p, st, h)
        return x + (y if c is None else y * (1.0 + self.lin(f"{p}.loop_gate", c)))

    def step(self, tok, pos):
        x = dequant_rows(self.data, self.t["token_embd.weight"], tok, tok + 1)[0].astype(np.float64)
        for i in range(self.nin):
            x = self.layer(i, 0, x, None, pos)
        base = state = x
        for k, c in enumerate(self.cond):
            x = r = state + base
            if k > 0:
                x = self.rms(x, self.W["loop_entry_norm.weight"]) * (1.0 + self.lin("loop_entry_gamma", c)) + self.lin("loop_entry_beta", c)
                if self.g("loop_input_mixing"):
                    x = x + base * self.lin("loop_input_mix", c)
            for i in range(self.nin, self.nin + self.nrec):
                x = self.layer(i, k, x, c, pos)
            beta = sig(self.lin("state_update", r)) * np.logaddexp(0.0, self.W["state_alpha.weight"])
            state = state + beta * (x - state) * (self.lin("loop_exit_gate", c) + (1.0 if k == 0 else 0.0))
        x = state
        for i in range(self.nin + self.nrec, self.nin + self.nrec + self.nout):
            x = self.layer(i, 0, x, self.cond[-1], pos)
        head = self.W.get("output.weight")
        if head is None:
            head = dequant(self.data, self.t["token_embd.weight"]).astype(np.float64)
        return head @ self.rms(x, self.W["output_norm.weight"])
