# Lane flux, round 2 on Eva's PC (RTX 3070, native Windows): the new products and attention of `flux --gpu`, Vulkan with shorter
# submissions, and one fix to AIL's CUDA translation. Needs round 1's folder (pc-flux.ps1 -Part setup). Everything stays under
# that folder on E:; no installs, nothing on C:, no large PyTorch runs. ref.png must lie beside this script.
#   powershell -NoProfile -ExecutionPolicy Bypass -File pc-flux2.ps1 -Part build   two builds, no timing
#   powershell -NoProfile -ExecutionPolicy Bypass -File pc-flux2.ps1 -Part time    the timings, PC otherwise idle
# JOB_PARTS="check ours prof esrgan" picks parts of `time`. The last line says PASS or FAIL.
param([ValidateSet('build', 'time', 'all')][string]$Part = 'all', [string]$Work = 'E:\AIL\flux-gpu',
      [string]$Branch = 'claude/project-thread-454w00', [string]$Head = 'c89d71d7332120635693f4349a53e1bd8c3dda91')
$ErrorActionPreference = 'Stop'
function Fail([string]$m) { Write-Host "FAIL: $m"; exit 1 }
$env:TEMP = Join-Path $Work 'tmp'; $env:TMP = $env:TEMP
$env:AIL_CACHE_DIR = 'E:\AIL\ail-cache'
$env:AIL_FIX = '0'
$src = Join-Path $Work 'Ail-LLM'
$py = Join-Path $Work 'venv\Scripts\python.exe'
$bin = Join-Path $Work 'round2'
if (-not (Test-Path $py)) { Fail "no $py : run round 1's setup first" }
New-Item -ItemType Directory -Force $bin | Out-Null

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
function Write-Py([string]$name, [string]$body) { [IO.File]::WriteAllText((Join-Path $bin $name), $body.Replace("`r`n", "`n")) }

$fix = @'
import sys
p = sys.argv[1]; s = open(p, "rb").read()
for k in (b"self.mem_align(at, 3)", b"self.mem_align(at, 2)"):
    if s.count(k) != 1: sys.exit("ptx.ail is not the pinned one")
    s = s.replace(k, k + b".max(if p.space == SP_SHARED then p.al else 0)")
open(p, "wb").write(s)
'@
$job = @'
import os, re, shutil, subprocess, sys, threading, time
import numpy as np, psutil
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
W, B = sys.argv[1], sys.argv[2]
EXES = {n: os.path.join(B, f"ail-llm-{n}.exe") for n in ("pin", "vec")}
RES = os.path.join(W, "results-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())); os.makedirs(RES)
OUT = os.path.join(RES, "result.md")
M, X = os.path.join(W, "model"), os.path.join(W, "esrgan", "realesrgan-x4plus")
PARTS = os.environ.get("JOB_PARTS", "check ours prof esrgan").split()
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
def flux(exe, tag, size, *opts, env=None, limit=600, steps=4):
    ok, t = run([EXES[exe], "flux", M, P, "--seed", "7", "--size", str(size), "--steps", str(steps), "--verbose", "-o", os.path.join(RES, tag + ".png"), *opts], tag, env, limit)
    for l in t.splitlines():
        if l.startswith(("[flux]", "kernels", "text encoder")): put("    " + l)
    if not ok: bad.append(tag)
    return ok, t
def host(h, **k): return dict(k, AIL_GPU=h)
put("# round 2: flux and esrgan --gpu on " + smi("name,driver_version") + ", " + time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()))
put(f"{psutil.cpu_count(False)} cores, {psutil.virtual_memory().total >> 30} GB, load {psutil.cpu_percent(1.0):.0f}%, GPU in use {smi('utilization.gpu')}%, {vram()} MB; ail-llm {os.environ.get('JOB_HEAD')}; pin = AIL as pinned, vec = with the CUDA store fix")
vk = True
if "check" in PARTS:
    put("\n## 256x256 against PyTorch in f32 (ref.png; our CPU path is at 31.9 dB)")
    shutil.copy(os.path.join(B, "ref.png"), os.path.join(RES, "ref.png"))
    for x, h, n, e in (("pin", "cuda", "", {}), ("vec", "cuda", "", {}), ("vec", "cuda", "-half", {"AIL_FLUX_ATT": "half"}), ("vec", "vulkan", "", {})):
        g = f"{x}-{h}{n}-256"
        ok, _ = flux(x, g, 256, "--gpu", env=host(h, **e))
        if ok: put(f"    against f32: {psnr(g + '.png', 'ref.png')}")
        elif h == "vulkan": vk = False
if "ours" in PARTS:
    put("\n## 1024x1024, 4 steps, whole command")
    for i in range(3):
        for x in ("pin", "vec"): flux(x, f"{x}-cuda-1024-{i + 1}", 1024, "--gpu", env=host("cuda"))
    flux("vec", "vec-cuda-half-1024", 1024, "--gpu", env=host("cuda", AIL_FLUX_ATT="half"))
    old = sorted(d for d in os.listdir(W) if d.startswith("results-") and os.path.exists(os.path.join(W, d, "cuda-default-1024-1.png")))
    if old:
        shutil.copy(os.path.join(W, old[-1], "cuda-default-1024-1.png"), os.path.join(RES, "round1.png"))
        put(f"    against round 1's picture: pin {psnr('pin-cuda-1024-1.png', 'round1.png')}, vec {psnr('vec-cuda-1024-1.png', 'round1.png')}")
    put(f"    vec against pin: {psnr('vec-cuda-1024-1.png', 'pin-cuda-1024-1.png')}, half against exact: {psnr('vec-cuda-half-1024.png', 'vec-cuda-1024-1.png')}")
    # Vulkan: shorter submissions now. One step first; at the first failure nothing more runs on Vulkan.
    for g, n in (("vulkan-1024-one-step", 1), ("vulkan-1024-1", 4), ("vulkan-1024-2", 4)):
        if vk: vk = flux("vec", g, 1024, "--gpu", env=host("vulkan"), steps=n)[0]
    if not vk: put("    Vulkan stopped at its first failure")
if "prof" in PARTS:
    for x in ("pin", "vec"):
        put(f"\n## {x}: device time by job shape (CUDA, one step at 1024x1024)")
        ok, t = run([EXES[x], "flux", M, P, "--seed", "7", "--steps", "1", "--gpu", "--verbose", "-o", os.path.join(RES, "prof.png")], f"prof-{x}", host("cuda", AIL_GPU_CU_TIMING="2"), 180)
        runs = re.split(r"(?m)^cuda run: ", t)[1:]
        runs.sort(key=lambda r: -float(re.search(r"device ([\d.]+) ms", r)[1]))
        for r in runs[:2]:
            put("    run: " + r.splitlines()[0]); tab = {}
            for m in re.finditer(r"job \d+: (n \d+ tg \d+ bufs \d+) device ([\d.]+) us", r): v = tab.setdefault(m[1], [0, 0.0]); v[0] += 1; v[1] += float(m[2])
            for k, v in sorted(tab.items(), key=lambda q: -q[1][1])[:14]: put(f"      {k}: {v[0]} jobs, {v[1] / 1000:.1f} ms, {v[1] / v[0]:.0f} us each")
if "esrgan" in PARTS:
    X4, f = X, os.path.join(W, "esrgan", "in1024.png")
    put("\n## upscaling 1024x1024 by 4 (PyTorch warm ~2277 ms)")
    for x, h in (("pin", "cuda"), ("vec", "cuda"), ("vec", "vulkan")):
        if h == "vulkan" and not vk: continue
        for tile in (200, 512):
            for i in range(2):
                g = f"{x}-{h}-t{tile}-x1024-{i + 1}"
                ok, t = run([EXES[x], "esrgan", X4, f, os.path.join(RES, g + ".png"), "--gpu", "--stored", "--verbose", "--tile", str(tile)], g, host(h))
                ms = [int(m[1]) for m in re.finditer(r"esrgan: tile .* in (\d+) ms", t)]; put(f"    tiles {sum(ms)} ms ({len(ms)})")
                if not ok: bad.append(g)
    put(f"    vec against pin: {psnr('vec-cuda-t512-x1024-1.png', 'pin-cuda-t512-x1024-1.png')}, vulkan against pin: {psnr('vec-vulkan-t512-x1024-1.png', 'pin-cuda-t512-x1024-1.png')}")
    for x in ("pin", "vec"):
        ok, t = run([EXES[x], "esrgan", X4, os.path.join(W, "esrgan", "in512.png"), os.path.join(RES, "eprof.png"), "--gpu", "--stored", "--tile", "512"], f"eprof-{x}", host("cuda", AIL_ESRGAN_PROF="gpu"))
        put("    " + " ".join(l for l in t.splitlines() if "eg_" in l or "wn_" in l))
put(f"\n{time.time() - T0:.0f} s in all"); put("PASS" if not bad else "FAIL: " + ", ".join(bad)); put("result: " + OUT)
sys.exit(1 if bad else 0)
'@
Write-Py 'fix.py' $fix
Write-Py 'job.py' $job

if ($Part -ne 'time') {
    if ((Get-PSDrive E).Free -lt 20GB) { Fail 'under 20 GB free on E:' }
    if (-not (Test-Path (Join-Path $PSScriptRoot 'ref.png'))) { Fail 'ref.png is not beside this script' }
    Copy-Item (Join-Path $PSScriptRoot 'ref.png') (Join-Path $bin 'ref.png') -Force
    $ptx = 'std/gpu/ptx.ail'
    $ail = Join-Path $src '.ail-src'
    if (Test-Path (Join-Path $ail '.git')) { Step 'r2-ptx-pinned' 'git' @('checkout', '-q', '--', $ptx) $ail }
    Step 'r2-fetch' 'git' @('fetch', '-q', 'origin', $Branch) $src
    Step 'r2-checkout' 'git' @('checkout', '-q', '--detach', $Head) $src
    Step 'r2-build-pin' 'powershell' @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', 'run.ps1', 'build') $src
    Copy-Item (Join-Path $src 'build\ail-llm.exe') (Join-Path $bin 'ail-llm-pin.exe') -Force
    Step 'r2-fix' $py @("`"$(Join-Path $bin 'fix.py')`"", $ptx) $ail
    Step 'r2-build-vec' 'powershell' @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', 'run.ps1', 'build') $src
    Copy-Item (Join-Path $src 'build\ail-llm.exe') (Join-Path $bin 'ail-llm-vec.exe') -Force
    Step 'r2-ptx-back' 'git' @('checkout', '-q', '--', $ptx) $ail
    if ((Get-FileHash (Join-Path $bin 'ail-llm-pin.exe')).Hash -eq (Get-FileHash (Join-Path $bin 'ail-llm-vec.exe')).Hash) { Fail 'both builds are the same file: the fix did not get in' }
    if ($Part -eq 'build') { Write-Host 'PASS (build)'; exit 0 }
}
foreach ($x in 'pin', 'vec') { if (-not (Test-Path (Join-Path $bin "ail-llm-$x.exe"))) { Fail "no ail-llm-$x.exe: run -Part build first" } }
$env:JOB_HEAD = $Head
$ErrorActionPreference = 'Continue'
& $py (Join-Path $bin 'job.py') $Work $bin
exit $LASTEXITCODE
