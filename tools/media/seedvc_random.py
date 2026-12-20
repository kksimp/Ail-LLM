"""Random checkpoints of the voice converter at the real shapes, for testing `ail-llm seedvc weights`, `seedvc train`
and `seedvc run` where the real checkpoints are not at hand (a cloud box). The numbers are PyTorch's default
initialisation, so the sound is noise; every name and shape is the shipped models'.

    python3 tools/media/seedvc_random.py SEEDVC_DIR OUTDIR [--seed 0]

SEEDVC_DIR is a Seed-VC checkout (its modules/ and configs/); the speech recognizer's and vocoder's configs are read
from OUTDIR/whisper.json and OUTDIR/bigvgan.json (the files in the model caches). Writes OUTDIR/dit.pth,
campplus.bin, bigvgan.pt, rmvpe.pt and whisper/model.safetensors: the arguments of `seedvc weights`.
"""
import argparse, json, os, sys

import torch, yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seedvc"); ap.add_argument("out"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    sys.path.insert(0, a.seedvc)
    if not hasattr(torch.jit, "script"):          # newer PyTorch dropped TorchScript; Seed-VC only decorates with it
        torch.jit.script = lambda f: f
    import types                                  # the regulator imports dac's quantizer, unused at these settings
    for m in ["dac", "dac.nn", "dac.nn.quantize"]:
        sys.modules.setdefault(m, types.ModuleType(m))
    sys.modules["dac.nn.quantize"].VectorQuantize = None
    torch.manual_seed(a.seed)
    from modules.commons import recursive_munch, build_model
    cfg = yaml.safe_load(open(os.path.join(a.seedvc, "configs/presets/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml")))
    nets = build_model(recursive_munch(cfg["model_params"]), stage="DiT")
    torch.save({"net": {k: v.state_dict() for k, v in nets.items()}}, os.path.join(a.out, "dit.pth"))

    from modules.campplus.DTDNN import CAMPPlus
    sv = CAMPPlus(feat_dim=80, embedding_size=192).state_dict()     # the shipped file keeps the older names
    sv = {("xvector." + k if k.startswith(("dense.", "stats.")) else k): v for k, v in sv.items()}
    torch.save(sv, os.path.join(a.out, "campplus.bin"))

    from modules.rmvpe import E2E
    torch.save(E2E(4, 1, (2, 2)).state_dict(), os.path.join(a.out, "rmvpe.pt"))

    from modules.bigvgan import bigvgan
    h = bigvgan.AttrDict(json.load(open(os.path.join(a.out, "bigvgan.json"))))
    torch.save({"generator": bigvgan.BigVGAN(h, use_cuda_kernel=False).state_dict()}, os.path.join(a.out, "bigvgan.pt"))

    from transformers import WhisperConfig, WhisperModel
    from safetensors.torch import save_file
    w = WhisperModel(WhisperConfig(**json.load(open(os.path.join(a.out, "whisper.json")))))
    os.makedirs(os.path.join(a.out, "whisper"), exist_ok=True)
    save_file({"model." + k: v.contiguous() for k, v in w.state_dict().items()}, os.path.join(a.out, "whisper/model.safetensors"))
    print(f"{a.out}: random checkpoints written")


if __name__ == "__main__":
    main()
