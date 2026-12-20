"""Reference for `ail-llm seedvc ovcheck`: the tone-color converter (OpenVoice V2) that Seed-VC's training uses to make
the "other voice" copy of each clip, in PyTorch, on random weights of the real shapes (nothing downloaded), dumped so
the AIL port can be checked number by number.

    python3 tools/media/seedvc_ov_ref.py SEEDVC_DIR CONFIG.json OUTDIR [--seconds 2.5] [--seed 0]

SEEDVC_DIR is a Seed-VC checkout (modules/openvoice); CONFIG.json the converter's config (converter/config.json).
Writes OUTDIR/checkpoint.pth ({"model": state dict}, weight norm kept as the shipped file keeps it), se_db.pt (a bare
[8, 256] tensor, as the shipped speaker table), wave.f32 (22.05 kHz) and the stages of `extract_se` and `convert`
(tau 0.3) as frame-major singles: spec, se, eps (the posterior's noise), z, zp, zhat, audio; meta.json.
"""
import argparse, json, os, sys

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seedvc"); ap.add_argument("config"); ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=2.5); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    sys.path.insert(0, a.seedvc)
    if not hasattr(torch.jit, "script"):          # newer PyTorch dropped TorchScript; only a decorator here
        torch.jit.script = lambda f: f
    from modules.openvoice import models, utils
    from modules.openvoice.mel_processing import spectrogram_torch
    hps = utils.get_hparams_from_file(a.config)
    torch.manual_seed(a.seed)
    m = models.SynthesizerTrn(0, hps.data.filter_length // 2 + 1, n_speakers=hps.data.n_speakers, **hps.model).eval()
    with torch.no_grad():                         # the couplings' output convs start at zero; give them numbers
        for n, p in m.named_parameters():
            if ".post." in n:
                p.normal_(0, 0.02)
    os.makedirs(a.out, exist_ok=True)
    torch.save({"model": m.state_dict()}, os.path.join(a.out, "checkpoint.pth"))
    db = torch.randn(8, 256) * 0.1
    torch.save(db, os.path.join(a.out, "se_db.pt"))

    def dump(name, x):
        np.asarray(x.detach().float().contiguous().numpy(), dtype="<f4").tofile(os.path.join(a.out, name + ".f32"))

    sr = hps.data.sampling_rate
    n = int(sr * a.seconds)
    t = torch.arange(n) / sr
    g = torch.Generator().manual_seed(a.seed + 7)
    wave = 0.3 * torch.sin(2 * torch.pi * 220 * t * (1 + 0.01 * torch.sin(2 * torch.pi * 5 * t))) + 0.02 * torch.randn(n, generator=g)
    dump("wave", wave)
    hop = hps.data.hop_length
    with torch.no_grad():
        spec = spectrogram_torch(wave[None], hps.data.filter_length, sr, hop, hps.data.win_length, center=False)
        dump("spec", spec[0].T)
        se = m.ref_enc(spec.transpose(1, 2))              # extract_se for one clip: [1, 256]
        dump("se", se[0])
        tgt = db[3:4]
        lengths = torch.tensor([n // hop]).clamp(min=1, max=spec.size(2))
        eps = torch.randn(1, hps.model.inter_channels, spec.size(2), generator=g)
        dump("eps", eps[0].T)
        real = torch.randn_like
        models.torch.randn_like = lambda x: eps
        g_src, g_tgt = se.unsqueeze(-1), tgt.unsqueeze(-1)
        z, _, _, mask = m.enc_q(spec, lengths, g=torch.zeros_like(g_src) if m.zero_g else g_src, tau=0.3)
        models.torch.randn_like = real
        zp = m.flow(z, mask, g=g_src)
        zh = m.flow(zp, mask, g=g_tgt, reverse=True)
        audio = m.dec(zh * mask, g=torch.zeros_like(g_tgt) if m.zero_g else g_tgt)
        dump("z", z[0].T); dump("zp", zp[0].T); dump("zhat", zh[0].T); dump("audio", audio[0, 0])
    json.dump({"samples": n, "frames": spec.size(2), "target": 3, "tau": 0.3}, open(os.path.join(a.out, "meta.json"), "w"))
    print(f"{a.out}: {spec.size(2)} frames, {audio.size(-1)} samples out")


if __name__ == "__main__":
    main()
