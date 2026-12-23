"""accept.py --gpu: every command three times, as Lyric Studio runs it on a Mac.

  cpu     without the GPU's flags
  gpu     with them: the same checks against the reference, the output against the CPU's, and no word on stderr of a
          part that went back to the CPU
  broken  with them and a GPU that cannot be opened (the short inputs): the same checks, and either ail-llm did the
          work on the CPU and said so, or it stopped with a message and Lyric Studio's second run on the CPU passed
"""
import json, os, re, sys, time
import numpy as np

# command: the GPU's flags, the name `ail-llm features` lists (none: always there), whether the app runs it again on
# the CPU when it exits with an error
FLAGS = {
    "demucs": (["--gpu"], "demucs-gpu", True), "clap": (["--gpu"], "clap-gpu", True), "dereverb": (["--gpu"], "dereverb-gpu", True),
    "whisper": (["--gpu"], "whisper-gpu", True), "fa-serve": (["--gpu"], "fa-serve-gpu", False), "esrgan": (["--gpu"], "esrgan-gpu", True),
    "seedvc run": (["--gpu"], "seedvc-gpu", False), "flux": (["--gpu"], None, False), "ace-lm": (["--device", "MTL0"], None, False),
    "ace-synth": (["--device", "MTL0"], "ace-synth-gpu", False), "chat": (["--gpu-token", "q35", "--gpu-ctx", "8192"], "q35-greedy", False)}
BACK = re.compile(r"(on the CPU|CPU's exact path|on the GPU unavailable|GPU plan not used)", re.I)
# A GPU that is not there: Vulkan with no driver listed (on a Mac: no Vulkan loader at all).
BROKEN = {"AIL_GPU": "vulkan", "VK_ICD_FILENAMES": "/nonexistent.json", "VK_DRIVER_FILES": "/nonexistent.json"}


def command(args):
    if args[0] == "seedvc":
        return "seedvc run" if args[1] == "run" else None
    return args[0] if args[0] in FLAGS else "chat" if "--chat" in args or args[0] == "serve" else None


class Passes:
    def __init__(self, acc):
        self.acc, self.mode, self.runs = acc, "", []
        self.names = set(acc.run(["features"]).out.split())

    def flags(self, cmd):
        f, feature, again = FLAGS[cmd]
        return (f if feature is None or feature in self.names else None), again

    def args(self, args):
        """The arguments and environment of this pass, and the command (None: one that has no GPU path)."""
        cmd = command(args)
        if cmd is None:
            return args, {}, None
        if "--device" in args:      # ace-lm's checks name the device the app names
            i = args.index("--device")
            args = args[:i] + args[i + 2:]
        flags, _ = self.flags(cmd)
        return (args if self.mode == "cpu" else args + (flags or [])), (BROKEN if self.mode == "broken" else {}), cmd

    def run(self, go, args):
        a, env, cmd = self.args(args)
        r = go(a, env)
        if cmd is None:
            return r
        r.cmd, r.args, r.first, r.again = cmd, args, r.err, False
        self.runs.append(r)
        if r.rc != 0 and self.mode != "cpu" and self.flags(cmd)[1]:
            q = go(args, {})
            q.cmd, q.args, q.first, q.again = cmd, args, r.err, True
            self.runs[-1] = r = q
        return r

    def check(self, k, function, broken):
        """Check `k` (function(mode) runs it) in every pass. `broken`: also with a broken GPU."""
        acc, seen = self.acc, {}
        for mode in ["cpu", "gpu"] + (["broken"] if broken else []):
            self.mode, self.runs, acc.OUT = mode, [], os.path.join(acc.STAMPED, mode, k)
            os.makedirs(acc.OUT, exist_ok=True)
            function(mode)
            seen[mode] = self.runs, acc.OUT
            here = [r for r in self.runs if self.flags(r.cmd)[0]]
            if acc.A.no_ref and (bad := [r for r in self.runs if r.rc != 0]):
                acc.report(f"{k} [{mode}] runs", False, f"exit {bad[0].rc}: {acc.tail(bad[0])}")
            if not self.runs:
                break
            if mode != "cpu" and not here:
                acc.report(f"{k} [{mode}]", True, f"this build has no {FLAGS[self.runs[0].cmd][1]}: skipped")
                break
            said = [next((l.strip() for l in r.first.splitlines() if BACK.search(l)), "") for r in here]
            if mode == "gpu":
                bad = [s or acc.last(r.first) for r, s in zip(here, said) if s or r.again]
                acc.report(f"{k} [gpu] stays on the GPU", not bad, f"{len(here)} runs" + (f", {len(bad)} went back to the CPU: {bad[0][:200]}" if bad else ""))
                self.twins(k, seen["cpu"], seen["gpu"])
            elif mode == "broken":
                quiet = [r for r, s in zip(here, said) if not s and not r.again]
                hard = [r for r in here if acc.crashed(r) or "trap[" in r.first]
                acc.report(f"{k} [broken] says so", not quiet and not hard, f"{len(here)} runs, {sum(r.again for r in here)} stopped and were run again without the GPU: "
                           + (f"{len(quiet)} said nothing" if quiet else f"{len(hard)} crashed" if hard else (said[0] or acc.last(here[0].first))[:200]))
        self.mode = ""

    # ------------------------------------------------------------------- the GPU's output against the CPU's

    def twins(self, k, cpu, gpu):
        (ra, da), (rb, db) = cpu, gpu
        ok, notes = len(ra) == len(rb), []
        for a, b in zip(ra, rb):
            got = self.text_twin(a, b)
            if got:
                ok, _ = ok and got[0], notes.append(got[1])
        for root, _, files in os.walk(da):
            for f in sorted(files):
                p, q = os.path.join(root, f), os.path.join(db, os.path.relpath(root, da), f)
                got = (False, f"{f} missing") if not os.path.exists(q) else self.file_twin(k, p, q)
                if got:
                    ok, _ = ok and got[0], notes.append(got[1])
        cost = f"; {sum(r.secs for r in ra):.1f} s and {max(r.mb for r in ra)} MB on the CPU, {sum(r.secs for r in rb):.1f} s and {max(r.mb for r in rb)} MB on the GPU" if ra and rb else ""
        self.acc.report(f"{k} [gpu] against the CPU", ok and bool(notes), "; ".join(notes) + cost)

    def text_twin(self, a, b):
        """Answers on standard output."""
        if a.cmd not in ("clap", "fa-serve", "chat") or "--temp" in a.args:
            return None
        if a.cmd == "chat":
            same = answer(a) == answer(b)
            return same, "same answer" if same else f"answers differ: {answer(a)[:150]!r} and on the GPU {answer(b)[:150]!r}"
        x, y = ([json.loads(l) for l in r.out.splitlines() if l.startswith("{")] for r in (a, b))
        if a.cmd == "clap":
            x, y = x[-1], y[-1]
            off = max(abs(v - y["scores"].get(n, 99)) for n, v in x["scores"].items())
            return x["tags"] == y["tags"] and x["effects"] == y["effects"] and off <= 0.0101, f"tags {'the same' if x['tags'] == y['tags'] else 'differ'}, scores within {off:.3f}"
        x, y = ([w for j in z for w in j.get("placed") or []] for z in (x, y))
        same = sum(p[:3] == q[:3] for p, q in zip(x, y))
        ctc = max((abs(p[3] - q[3]) for p, q in zip(x, y)), default=0)
        return len(x) == len(y) and same >= len(x) - len(x) // 1000 and ctc <= 0.0021, f"{same} of {len(x)} word times the same, ctc within {ctc:.4f}"

    def file_twin(self, k, p, q):
        acc, name = self.acc, os.path.basename(p)
        if name.endswith(".wav"):
            (x, sr), (y, sy) = acc.read(p), acc.read(q)
            if sr != sy or x.shape != y.shape or not np.isfinite(y).all():
                return False, f"{name}: {x.shape} at {sr} Hz, on the GPU {y.shape} at {sy} Hz"
            d, big = acc.snr(y, x), np.abs(x - y).max(initial=0)
            if k == "demucs":
                return big * 32768 <= 2.0, f"{name} within {big * 32768:.1f} 16-bit steps"
            if k == "dereverb":
                return d >= 20 or big < 1e-3, f"{name} {d:.0f} dB"
            a, b = acc.logmel(x, sr), acc.logmel(y, sr)
            c = 1.0 if a.std() < 1e-6 and b.std() < 1e-3 else float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
            where = os.path.join(os.path.basename(os.path.dirname(p)), name)
            loose = any(w in where for w in ("final", "resing", "lego")) or k == "seedvc"
            return c >= (0.9 if loose else 0.97) or d >= 25, f"{where} {d:.1f} dB, log-mel {c:.4f}"
        if name.endswith(".png"):
            from PIL import Image
            x, y = (np.asarray(Image.open(f).convert("RGB")).astype(np.float64) for f in (p, q))
            if x.shape != y.shape:
                return False, f"{name}: {x.shape} and {y.shape}"
            big, mse = np.abs(x - y).max(), ((x - y) ** 2).mean()
            psnr = 10 * np.log10(255 ** 2 / max(mse, 1e-9))
            return psnr > (50 if k == "esrgan" else 28), f"{name} within {big:.0f} of 255, {psnr:.1f} dB"
        if name == "logits.f32":
            x, y = (np.fromfile(f, "<f4").astype(np.float64) for f in (p, q))
            if len(x) != len(y):
                return False, f"{len(x)} and {len(y)} logits"
            u, v = (np.exp(l - l.max()) / np.exp(l - l.max()).sum() for l in (x, y))
            kl = float((u * (np.log(u + 1e-30) - np.log(v + 1e-30))).sum())
            return kl < 0.05, f"first distribution {kl:.4f} nats apart"
        if name.startswith("whisper-"):
            return acc.same_words(json.load(open(q)), json.load(open(p)))
        return None


def answer(r):
    """The text of a one-shot run, or of every request to `serve`."""
    if r.args[0] != "serve":
        return r.out.rstrip("\n")
    return "\n".join(j.get("text", "") for j in map(json.loads, filter(lambda l: l.startswith("{"), r.out.splitlines())) if j.get("done"))
