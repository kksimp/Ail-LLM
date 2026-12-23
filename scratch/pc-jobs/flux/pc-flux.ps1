# Lane flux: `ail-llm flux --gpu` and `ail-llm esrgan --gpu` on Eva's PC, native Windows, RTX 3070, against PyTorch.
# Everything stays under one folder on E: (no installs, nothing on C:, nothing deleted). Downloads about 21 GB into it.
#   powershell -NoProfile -ExecutionPolicy Bypass -File pc-flux.ps1 -Part setup   build ail-llm, Python in the folder, models
#   powershell -NoProfile -ExecutionPolicy Bypass -File pc-flux.ps1 -Part time    the timings, PC otherwise idle
#   JOB_PARTS="check ours prof ref esrgan" picks parts of `time`. The last line says PASS or FAIL.
param([ValidateSet('setup', 'build', 'time', 'all')][string]$Part = 'all', [string]$Work = 'E:\AIL\flux-gpu',
      [string]$Branch = 'claude/project-thread-454w00', [string]$Head = '784defdc06dfd6da891b85f4a43d6463950afecf', [string]$Exe = '')
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
function Fail([string]$m) { Write-Host "FAIL: $m"; exit 1 }
foreach ($d in 'model', 'model\text_encoder', 'model\transformer', 'model\vae', 'model\tokenizer', 'hf', 'tmp', 'cache', 'logs', 'tools', 'esrgan') { New-Item -ItemType Directory -Force (Join-Path $Work $d) | Out-Null }
$env:TEMP = Join-Path $Work 'tmp'; $env:TMP = $env:TEMP
$env:AIL_CACHE_DIR = 'E:\AIL\ail-cache'
$env:UV_CACHE_DIR = Join-Path $Work 'cache\uv'; $env:UV_PYTHON_INSTALL_DIR = Join-Path $Work 'tools\python'; $env:UV_PYTHON_PREFERENCE = 'only-managed'
$env:HF_HOME = Join-Path $Work 'hf'; $env:HF_HUB_DISABLE_TELEMETRY = '1'; $env:XDG_CACHE_HOME = Join-Path $Work 'cache'
$env:AIL_FIX = '0'
$src = Join-Path $Work 'Ail-LLM'
$py = Join-Path $Work 'venv\Scripts\python.exe'
if ($Exe -eq '') { $Exe = Join-Path $src 'build\ail-llm.exe' }

# Runs a program with its output in a log file; the exit code decides. (PowerShell 5.1 turns stderr lines into errors otherwise.)
function Step([string]$what, [string]$file, [string[]]$list, [string]$dir) {
    $log = Join-Path $Work "logs\$what"
    $p = Start-Process -FilePath $file -ArgumentList $list -WorkingDirectory $dir -NoNewWindow -PassThru -RedirectStandardOutput "$log.out" -RedirectStandardError "$log.err"
    $null = $p.Handle
    $p.WaitForExit()
    if ($p.ExitCode -ne 0) {
        Get-Content "$log.out", "$log.err" -Tail 15 | Write-Host
        Fail "$what (exit $($p.ExitCode), logs $log.out and .err)"
    }
    Write-Host "ok: $what"
}
function Get-File([string]$url, [string]$to) {
    if ((Test-Path $to) -and (Get-Item $to).Length -gt 0) { return }
    & curl.exe -fsSL --retry 4 -C - -o "$to.part" $url
    if ($LASTEXITCODE -ne 0) { Fail "download $url" }
    Move-Item "$to.part" $to
}
function Write-Py([string]$name, [string]$body) { [IO.File]::WriteAllText((Join-Path $Work $name), $body.Replace("`r`n", "`n")) }

# PyTorch in the reference's own library. Four bits (bitsandbytes nf4, sums in bf16) fit the card whole; the 16-bit weights do not,
# so they pass through it a block at a time. Each form is a process: load, then three pictures, the first of them the warm-up.
$ref = @'
import json, os, sys, time
t0 = time.perf_counter()
import torch
from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel
from transformers import AutoModelForCausalLM, BitsAndBytesConfig as TB
from diffusers import BitsAndBytesConfig as DB
work, form, side, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
repo, q4 = "black-forest-labs/FLUX.2-klein-4B", os.path.join(work, "nf4")
P = "a red fox sitting in snow, album cover"
bf = torch.bfloat16
def quantized():
    a = dict(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=bf)
    tr = Flux2Transformer2DModel.from_pretrained(repo, subfolder="transformer", quantization_config=DB(**a), torch_dtype=bf)
    te = AutoModelForCausalLM.from_pretrained(repo, subfolder="text_encoder", quantization_config=TB(**a), dtype=bf)
    return tr, te
if form == "prepare":
    from huggingface_hub import snapshot_download
    snapshot_download(repo, allow_patterns=["*.json", "*.txt", "*.jinja", "text_encoder/*", "transformer/*", "vae/*", "scheduler/*", "tokenizer/*"])
    if not os.path.exists(os.path.join(q4, "done")):
        tr, te = quantized(); tr.save_pretrained(os.path.join(q4, "transformer")); te.save_pretrained(os.path.join(q4, "text_encoder"))
        open(os.path.join(q4, "done"), "w").close()
    print("ready"); sys.exit(0)
os.environ["HF_HUB_OFFLINE"] = "1"
t1 = time.perf_counter()
if form == "nf4":
    tr = Flux2Transformer2DModel.from_pretrained(os.path.join(q4, "transformer"), torch_dtype=bf)
    te = AutoModelForCausalLM.from_pretrained(os.path.join(q4, "text_encoder"), dtype=bf)
    pipe = Flux2KleinPipeline.from_pretrained(repo, transformer=tr, text_encoder=te, torch_dtype=bf); pipe.to("cuda")
else:
    pipe = Flux2KleinPipeline.from_pretrained(repo, torch_dtype=bf)
    dev = torch.device("cuda")
    for m in (pipe.transformer, pipe.text_encoder):
        if hasattr(m, "enable_group_offload"): m.enable_group_offload(onload_device=dev, offload_type="block_level", num_blocks_per_group=1, use_stream=True)
        else:
            from diffusers.hooks import apply_group_offloading
            apply_group_offloading(m, onload_device=dev, offload_type="block_level", num_blocks_per_group=1, use_stream=True)
    pipe.vae.to(dev)
torch.cuda.synchronize(); t2 = time.perf_counter()
print(f"ref {form}: imports {t1 - t0:.2f} s, load {t2 - t1:.2f} s, {torch.cuda.memory_allocated() >> 20} MB on the card", flush=True)
pipe.set_progress_bar_config(disable=True)
sync = torch.cuda.synchronize
for i in range(3):
    marks = []
    def step(p, n, t, kw): sync(); marks.append(time.perf_counter()); return kw
    sync(); a = time.perf_counter()
    with torch.inference_mode():
        r = pipe.encode_prompt(prompt=P, device=torch.device("cuda"), num_images_per_prompt=1); sync(); b = time.perf_counter()
        im = pipe(prompt=None, prompt_embeds=r[0], height=side, width=side, num_inference_steps=4, guidance_scale=1.0,
                  generator=torch.Generator("cuda").manual_seed(7), callback_on_step_end=step).images[0]
    sync(); c = time.perf_counter()
    ms = [marks[0] - b] + [y - x for x, y in zip(marks, marks[1:])]
    print(f"ref {form} {side} run {i + 1}: whole {c - a:.2f} s, text encoder {b - a:.2f}, steps {' '.join('%.2f' % x for x in ms)} = {marks[-1] - b:.2f}, VAE and rest {c - marks[-1]:.2f}, peak {torch.cuda.max_memory_allocated() >> 20} MB", flush=True)
im.save(out)
'@
$sref = @'
import sys, time, numpy as np, torch
from PIL import Image
from spandrel import ModelLoader
pth, src, dst, tile = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
t = time.perf_counter(); m = ModelLoader(device="cuda").load_from_file(pth).model.eval().half().to(memory_format=torch.channels_last); torch.cuda.synchronize()
print(f"ref esrgan: load {time.perf_counter() - t:.2f} s")
a = np.asarray(Image.open(src).convert("RGB")); h, w = a.shape[:2]
for i in range(4):
    torch.cuda.synchronize(); t = time.perf_counter()
    x = torch.from_numpy(a.copy()).cuda().permute(2, 0, 1)[None].half().div(255).to(memory_format=torch.channels_last)
    o = torch.zeros((h * 4, w * 4, 3), dtype=torch.uint8, device="cuda")
    with torch.inference_mode():
        for y in range(0, h, tile):
            for z in range(0, w, tile):
                p = 10; y0, z0 = max(y - p, 0), max(z - p, 0); y1, z1 = min(y + tile, h), min(z + tile, w)
                r = m(x[:, :, y0:min(y1 + p, h), z0:min(z1 + p, w)])[0].float().clamp(0, 1).mul(255).round().byte().permute(1, 2, 0)
                o[4 * y:4 * y1, 4 * z:4 * z1] = r[4 * (y - y0):4 * (y1 - y0), 4 * (z - z0):4 * (z1 - z0)]
    b = o.cpu().numpy(); torch.cuda.synchronize()
    print(f"ref esrgan {w}x{h} tile {tile} run {i + 1}: {1e3 * (time.perf_counter() - t):.0f} ms, peak {torch.cuda.max_memory_allocated() >> 20} MB", flush=True)
Image.fromarray(b).save(dst)
'@
$job = @'
import os, re, shutil, subprocess, sys, threading, time
import numpy as np, psutil
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
W, EXE = sys.argv[1], sys.argv[2]
RES = os.path.join(W, "results-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())); os.makedirs(RES)
OUT = os.path.join(RES, "result.md")
M, X = os.path.join(W, "model"), os.path.join(W, "esrgan", "realesrgan-x4plus")
PARTS = os.environ.get("JOB_PARTS", "check ours prof ref esrgan").split()
HOSTS = os.environ.get("JOB_HOSTS", "cuda vulkan").split()
P = "a red fox sitting in snow, album cover"
T0, bad = time.time(), []
def put(s=""):
    print(s, flush=True)
    with open(OUT, "a", encoding="utf-8") as f: f.write(s + "\n")
SMI = shutil.which("nvidia-smi")
def smi(q):
    try: return subprocess.run([SMI, "--query-gpu=" + q, "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception: return ""
def vram():
    s = smi("memory.used").splitlines(); return int(s[0]) if s and s[0].isdigit() else 0
def run(cmd, tag, env=None, limit=600):
    e = dict(os.environ); e.update(env or {})
    base, peak, gpu, done = vram(), 0, [0], threading.Event()
    def watch():
        while not done.wait(0.25): gpu[0] = max(gpu[0], vram())
    log = os.path.join(RES, tag + ".log")
    with open(log, "wb") as o:
        t = time.perf_counter(); p = subprocess.Popen(cmd, stdout=o, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=e)
        threading.Thread(target=watch, daemon=True).start(); q = psutil.Process(p.pid)
        while p.poll() is None:
            try: i = q.memory_info(); peak = max(peak, getattr(i, "peak_wset", i.rss))
            except psutil.Error: pass
            if time.perf_counter() - t > limit: p.kill(); p.wait(); put(f"  {tag}: stopped after {limit} s"); break
            time.sleep(0.01)
        wall = time.perf_counter() - t
    done.set(); text = open(log, encoding="utf-8", errors="replace").read()
    put(f"- {tag}: {wall:.2f} s wall, peak {peak >> 20} MB, GPU memory +{max(0, gpu[0] - base)} MB" + ("" if p.returncode == 0 else f", EXIT {p.returncode}: " + " / ".join(text.splitlines()[-4:])))
    return p.returncode == 0, text
def psnr(a, b):
    try: x, y = [np.asarray(Image.open(os.path.join(RES, f)).convert("RGB")).astype(np.float32) for f in (a, b)]
    except Exception as z: return f"no comparison ({type(z).__name__})"
    m = float(((x - y) ** 2).mean()); return "same pixels" if m == 0 else "%.1f dB" % (10 * np.log10(65025 / m))
def flux(tag, size, *opts, env=None, limit=600, steps=4):
    ok, t = run([EXE, "flux", M, P, "--seed", "7", "--size", str(size), "--steps", str(steps), "--verbose", "-o", os.path.join(RES, tag + ".png"), *opts], tag, env, limit)
    for l in t.splitlines():
        if l.startswith(("[flux]", "kernels", "text encoder")): put("    " + l)
    if not ok: bad.append(tag)
    return ok, t
def host(h, **k): return dict(k, AIL_GPU=h)
put("# flux and esrgan --gpu on " + smi("name,driver_version") + ", " + time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()))
put(f"{psutil.cpu_count(False)} cores, {psutil.virtual_memory().total >> 30} GB, load {psutil.cpu_percent(1.0):.0f}%, GPU in use {smi('utilization.gpu')}%, {vram()} MB; ail-llm {os.environ.get('JOB_HEAD')}")
if "check" in PARTS:
    put("\n## the picture at 256x256 against our CPU path")
    flux("cpu256", 256, limit=900)
    for h in HOSTS:
        for n, e in (("default", {}), ("half", {"AIL_FLUX_ATT": "half"}), ("plainwino", {"AIL_WINO_MUL": "plain"})):
            if flux(f"{h}-{n}-256", 256, "--gpu", env=host(h, **e))[0]: put(f"    against the CPU: {psnr(f'{h}-{n}-256.png', 'cpu256.png')}")
if "ours" in PARTS:
    put("\n## 1024x1024, 4 steps, whole command")
    for h in HOSTS:
        for n, e in (("default", {}), ("half", {"AIL_FLUX_ATT": "half"}), ("t32", {"AIL_FLUX_GEMM": "32"})):
            for i in range(3 if n == "default" else 2): flux(f"{h}-{n}-1024-{i + 1}", 1024, "--gpu", env=host(h, AIL_FLUX_PROF="1", **e))
        put(f"    half against default: {psnr(f'{h}-half-1024-1.png', f'{h}-default-1024-1.png')}")
if "prof" in PARTS:
    put("\n## each job's time on the device (CUDA, one step at 1024x1024; slower than a normal run)")
    ok, t = run([EXE, "flux", M, P, "--seed", "7", "--steps", "1", "--gpu", "--verbose", "-o", os.path.join(RES, "prof.png")], "prof", host("cuda", AIL_GPU_CU_TIMING="2"), 180)
    ls = t.splitlines(); put(f"    {len(ls)} lines in {os.path.join(RES, 'prof.log')}")
if "ref" in PARTS:
    put("\n## PyTorch (the first run of a process warms up)")
    for f in ("nf4", "bf16"):
        ok, t = run([sys.executable, os.path.join(W, "ref.py"), W, f, "1024", os.path.join(RES, f"ref-{f}.png")], f"ref-{f}", None, 900)
        for l in t.splitlines():
            if l.startswith("ref "): put("    " + l)
if "esrgan" in PARTS:
    src = os.path.join(W, "esrgan", "in1024.png")
    if not os.path.exists(src):
        c = os.path.join(RES, "cuda-default-1024-1.png"); shutil.copy(c, src) if os.path.exists(c) else flux("in", 1024, "--gpu")[0] and shutil.copy(os.path.join(RES, "in.png"), src)
    half = os.path.join(W, "esrgan", "in512.png")
    if not os.path.exists(half): Image.open(src).convert("RGB").resize((512, 512), 3).save(half)
    for size, f in ((512, half), (1024, src)):
        put(f"\n## upscaling {size}x{size} by 4")
        for h in HOSTS:
            for n, tile, e in (("default", 200, {}), ("t256", 256, {}), ("t512", 512, {}), ("plain", 200, {"AIL_WINO_MUL": "plain"})):
                for i in range(2):
                    g = f"{h}-{n}-x{size}-{i + 1}"
                    ok, t = run([EXE, "esrgan", X, f, os.path.join(RES, g + ".png"), "--gpu", "--stored", "--verbose", "--tile", str(tile)], g, host(h))
                    ls = t.splitlines(); ms = [int(m[1]) for m in re.finditer(r"esrgan: tile .* in (\d+) ms", t)]
                    ld = re.search(r"product (.*), (\d+) MB on the device, loaded in (\d+) ms", t); wr = re.search(r"PNG written in (\d+) ms", t)
                    put(f"    tiles {sum(ms)} ms ({len(ms)}), {ld[0] if ld else 'no load line'}, PNG {wr[1] if wr else '?'} ms")
                    if not ok: bad.append(g)
            for n in ("default", "t256", "t512"): put(f"    {h} {n} against plain: {psnr(f'{h}-{n}-x{size}-1.png', f'{h}-plain-x{size}-1.png')}")
        tile = 512 if size == 1024 else size
        ok, t = run([sys.executable, os.path.join(W, "sref.py"), os.path.join(W, "esrgan", "RealESRGAN_x4plus.pth"), f, os.path.join(RES, f"torch-x{size}.png"), str(tile)], f"torch-x{size}")
        for l in t.splitlines():
            if l.startswith("ref "): put("    " + l)
        put(f"    ours against PyTorch: {psnr(f'cuda-t512-x{size}-1.png', f'torch-x{size}.png')}")
        tool = os.path.join(W, "esrgan", "ncnn", "realesrgan-ncnn-vulkan.exe")
        for i in range(2): run([tool, "-i", f, "-o", os.path.join(RES, f"ncnn-x{size}-{i + 1}.png"), "-n", "realesrgan-x4plus", "-s", "4", "-m", os.path.join(W, "esrgan", "ncnn", "models")], f"ncnn-x{size}-{i + 1}")
    ok, t = run([EXE, "esrgan", X, half, os.path.join(RES, "eprof.png"), "--gpu", "--stored", "--tile", "512"], "eprof", host("cuda", AIL_ESRGAN_PROF="gpu"))
    put("    " + " ".join(l for l in t.splitlines() if "eg_" in l))
put(f"\n{time.time() - T0:.0f} s in all"); put("PASS" if not bad else "FAIL: " + ", ".join(bad)); put("result: " + OUT)
sys.exit(1 if bad else 0)
'@
Write-Py 'ref.py' $ref
Write-Py 'sref.py' $sref
Write-Py 'job.py' $job

if ($Part -ne 'time') {
    if ((Get-PSDrive E).Free -lt 45GB) { Fail 'under 45 GB free on E:' }
    if (-not (Test-Path (Join-Path $src '.git'))) { Step 'clone' 'git' @('clone', '-q', 'https://github.com/kksimp/Ail-LLM', "`"$src`"") $Work }
    Step 'fetch' 'git' @('fetch', '-q', 'origin', $Branch) $src
    Step 'checkout' 'git' @('checkout', '-q', '--detach', $Head) $src
    Step 'build' 'powershell' @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', 'run.ps1', 'build') $src
    if ($Part -eq 'build') { Write-Host 'PASS (build)'; exit 0 }
    $hf = 'https://huggingface.co/mflux-community/flux2-klein-4b-mflux-q4/resolve/794cd159538149ad9830848508c31f0ea7088e58'
    foreach ($f in 'text_encoder/0.safetensors', 'text_encoder/1.safetensors', 'text_encoder/model.safetensors.index.json', 'transformer/0.safetensors', 'transformer/1.safetensors',
        'transformer/model.safetensors.index.json', 'vae/0.safetensors', 'vae/model.safetensors.index.json', 'tokenizer/chat_template.jinja', 'tokenizer/tokenizer.json', 'tokenizer/tokenizer_config.json') {
        Get-File "$hf/$f" (Join-Path $Work ('model\' + $f.Replace('/', '\')))
    }
    $gh = 'https://github.com/xinntao/Real-ESRGAN/releases/download'
    Get-File "$gh/v0.1.0/RealESRGAN_x4plus.pth" (Join-Path $Work 'esrgan\RealESRGAN_x4plus.pth')
    Get-File "$gh/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-windows.zip" (Join-Path $Work 'esrgan\ncnn.zip')
    if (-not (Test-Path (Join-Path $Work 'esrgan\ncnn\realesrgan-ncnn-vulkan.exe'))) { Expand-Archive (Join-Path $Work 'esrgan\ncnn.zip') (Join-Path $Work 'esrgan\ncnn') -Force }
    foreach ($e in 'param', 'bin') { Copy-Item (Join-Path $Work "esrgan\ncnn\models\realesrgan-x4plus.$e") (Join-Path $Work 'esrgan') -Force }
    $uv = Join-Path $Work 'tools\uv.exe'
    if (-not (Test-Path $uv)) {
        $zip = Join-Path $Work 'tools\uv.zip'
        Get-File 'https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-pc-windows-msvc.zip' $zip
        Expand-Archive $zip (Join-Path $Work 'tools') -Force
    }
    if (-not (Test-Path $py)) { Step 'venv' $uv @('venv', '-p', '3.12', "`"$(Join-Path $Work 'venv')`"") $Work }
    Step 'pip-torch' $uv @('pip', 'install', '-p', "`"$py`"", 'torch==2.16.0', 'torchvision', '--index-url', 'https://download.pytorch.org/whl/cu132') $Work
    Step 'pip' $uv @('pip', 'install', '-p', "`"$py`"", 'diffusers==0.43.0', 'transformers==5.27.1', 'accelerate==1.16.0', 'bitsandbytes==0.51.0', 'spandrel==0.4.2', 'psutil', 'pillow', 'numpy') $Work
    Step 'cuda' $py @('-c', '"import torch,sys; print(torch.__version__, torch.cuda.is_available()); sys.exit(0 if torch.cuda.is_available() else 1)"') $Work
    Step 'reference' $py @("`"$(Join-Path $Work 'ref.py')`"", "`"$Work`"", 'prepare', '0', 'none') $Work
    if ($Part -eq 'setup') { Write-Host 'PASS (setup)'; exit 0 }
}
if (-not (Test-Path $Exe)) { Fail "no $Exe : run -Part setup first" }
if (-not (Test-Path $py)) { Fail 'no Python environment: run -Part setup first' }
$env:JOB_HEAD = $Head
$ErrorActionPreference = 'Continue'
& $py (Join-Path $Work 'job.py') $Work $Exe
exit $LASTEXITCODE
