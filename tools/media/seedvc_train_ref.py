#!/usr/bin/env python3
"""Reference for `ail-llm seedvc gradcheck`: the voice converter's fine-tuning step in PyTorch, on random weights of
the real shapes, dumped so the AIL trainer can be checked number by number.

    python3 tools/media/seedvc_train_ref.py SEEDVC_DIR OUTDIR [--frames 160] [--keep 5] [--steps 2] [--drop]

SEEDVC_DIR is a Seed-VC checkout (its modules/ and configs/presets/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml).
Writes OUTDIR/weights.safetensors (the estimator as `dit.estimator.*`, weight norm folded, single precision) and the
dump: meta.json, the estimator's inputs (y, prompt, mu, style; frame-major singles), the target velocity u, the first
velocity out0, every trainable tensor's gradient of the first step (g.NAME.f32) and the trainable tensors before and
after each step (pN.NAME.f32). The step is train.py's: L1 outside the prompt, clip_grad_norm_ 10, AdamW (1e-5, betas
0.9/0.98, eps 1e-6, weight decay 0.01), ExponentialLR 0.999996; vc_train.py's trainable set (top `keep` layers, the
transformer's norm, final_mlp). Needs PyTorch, pyyaml and munch; nothing downloaded.
"""
import argparse, json, os, sys
import numpy as np
import torch, yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seedvc"); ap.add_argument("out")
    ap.add_argument("--frames", type=int, default=160); ap.add_argument("--keep", type=int, default=5)
    ap.add_argument("--steps", type=int, default=2); ap.add_argument("--drop", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    sys.path.insert(0, a.seedvc)
    if not hasattr(torch.jit, "script"):        # newer PyTorch dropped TorchScript; Seed-VC only decorates with it
        torch.jit.script = lambda f: f
    from modules.commons import recursive_munch
    from modules.flow_matching import CFM
    from safetensors.torch import save_file
    cfg = yaml.safe_load(open(os.path.join(a.seedvc, "configs/presets/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml")))
    torch.manual_seed(a.seed)
    cfm = CFM(recursive_munch(cfg["model_params"]))   # the length regulator stays frozen and is not needed here
    est = cfm.estimator
    est.setup_caches(max_batch_size=1, max_seq_length=8192)
    est.eval()                                   # class dropout by hand (mask_content), the same in AIL
    os.makedirs(a.out, exist_ok=True)

    # the weights as `seedvc` reads them
    sd = {k: v.detach().float() for k, v in cfm.state_dict().items() if v.is_floating_point()}
    for k in [k for k in sd if k.endswith(".weight_g")]:
        base = k[:-2]
        gg, vv = sd.pop(k), sd.pop(base + "_v")
        sd[base] = gg * vv / vv.norm(dim=tuple(range(1, vv.dim())), keepdim=True)
    sd = {"dit." + k: v.contiguous() for k, v in sd.items()}
    save_file(sd, os.path.join(a.out, "weights.safetensors"))

    layers = est.transformer.layers
    keep = max(1, min(len(layers), a.keep))
    train = {}
    for name, prm in est.named_parameters():
        top = name.startswith("transformer.layers.") and int(name.split(".")[2]) >= len(layers) - keep
        head = name.startswith(("transformer.norm", "final_mlp", "skip_in_linear"))
        prm.requires_grad_(top or head)
        if top or head:
            train["dit.estimator." + name] = prm
    from torch.optim import AdamW
    opt = AdamW([p for p in cfm.parameters() if p.requires_grad], lr=1e-5, betas=(0.9, 0.98), eps=1e-6, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.999996)

    T = a.frames
    g = torch.Generator().manual_seed(a.seed + 1)
    x1 = torch.randn(1, 128, T, generator=g) * 2 - 5
    z = torch.randn(1, 128, T, generator=g)
    mu = torch.randn(1, T, 768, generator=g)
    style = torch.randn(1, 192, generator=g)
    t = torch.rand(1, generator=g)
    pl = int(T * 0.3)
    sigma = cfm.sigma_min
    tt = t.view(1, 1, 1)
    y = (1 - (1 - sigma) * tt) * z + tt * x1
    u = x1 - (1 - sigma) * z
    prompt = torch.zeros_like(x1)
    prompt[:, :, :pl] = x1[:, :, :pl]
    y[:, :, :pl] = 0

    def dump(name, x):
        np.asarray(x.detach().float().contiguous().numpy(), dtype="<f4").tofile(os.path.join(a.out, name + ".f32"))

    fm = lambda x: x[0].transpose(0, 1)          # [1, C, T] -> frame-major
    dump("y", fm(y)); dump("prompt", fm(prompt)); dump("mu", mu[0]); dump("style", style[0]); dump("u", fm(u))
    for n, p in train.items():
        dump(f"p0.{n}", p)
    losses, norms = [], []
    x_lens = torch.tensor([T])
    for s in range(a.steps):
        out = est(y, prompt, x_lens, t, style, mu, mask_content=a.drop)
        if s == 0:
            dump("out0", fm(out))
        loss = torch.nn.functional.l1_loss(out[0, :, pl:T], u[0, :, pl:T])
        opt.zero_grad()
        loss.backward()
        if s == 0:
            for n, p in train.items():
                dump(f"g.{n}", p.grad)
        norms.append(float(torch.nn.utils.clip_grad_norm_(cfm.parameters(), 10.0)))
        opt.step(); sched.step()
        losses.append(float(loss))
        for n, p in train.items():
            dump(f"p{s + 1}.{n}", p)
    json.dump({"nt": T, "prompt_len": pl, "t": float(t), "keep": keep, "steps": a.steps, "drop": int(a.drop),
               "losses": losses, "norms": norms}, open(os.path.join(a.out, "meta.json"), "w"))
    print(f"{a.out}: {len(train)} trainable tensors, losses {losses}, grad norms {norms}")


if __name__ == "__main__":
    main()
