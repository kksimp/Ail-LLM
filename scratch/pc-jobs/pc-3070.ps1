# Lane whisper-enc: `whisper --gpu` (the speech recognizer's encoder on the GPU) on Eva's PC, native Windows, RTX 3070.
# Everything stays under one folder on E: (no installs, nothing on C:, nothing deleted). Text results only.
#   powershell -NoProfile -ExecutionPolicy Bypass -File pc-3070.ps1 -Part setup   build ail-llm, Python in a folder, downloads (about 8 GB)
#   powershell -NoProfile -ExecutionPolicy Bypass -File pc-3070.ps1 -Part time    the timings: 35 minutes at most, PC otherwise idle
# The bar: the same words and word times as our own CPU path, for CUDA and for Vulkan. The last lines say PASS or FAIL.
# openai-whisper on CUDA in 16-bit is the speed reference; its words are shown but not in the verdict.
param([ValidateSet('setup', 'time', 'all')][string]$Part = 'all', [string]$Work = 'E:\AIL\whisper-gpu',
      [string]$Branch = 'claude/project-thread-vwowmo', [string]$Head = '8f354317dfd01fc25732f50b245a1e84e07bfb7d', [string]$Exe = '')
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
function Fail([string]$m) { Write-Host "FAIL: $m"; exit 1 }
foreach ($d in 'model', 'audio', 'ref-model', 'tmp', 'cache', 'logs', 'tools') { New-Item -ItemType Directory -Force (Join-Path $Work $d) | Out-Null }
$env:TEMP = Join-Path $Work 'tmp'; $env:TMP = $env:TEMP
$env:AIL_CACHE_DIR = 'E:\AIL\ail-cache'
$env:UV_CACHE_DIR = Join-Path $Work 'cache\uv'; $env:UV_PYTHON_INSTALL_DIR = Join-Path $Work 'tools\python'; $env:UV_PYTHON_PREFERENCE = 'only-managed'
$env:XDG_CACHE_HOME = Join-Path $Work 'cache'; $env:NUMBA_CACHE_DIR = Join-Path $Work 'cache\numba'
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
    & curl.exe -fsSL --retry 4 -o "$to.part" $url
    if ($LASTEXITCODE -ne 0) { Fail "download $url" }
    Move-Item "$to.part" $to
}
function Write-Py([string]$name, [string]$body) { [IO.File]::WriteAllText((Join-Path $Work $name), $body.Replace("`r`n", "`n")) }

$prep = @'
# The clips as 16 kHz mono WAV: the speech clip's first 60 s, the sung clip's first 90 s.
import os, sys, wave
import av
A = sys.argv[1]
def conv(src, dst, secs):
    if os.path.exists(dst): return
    r, left, buf = av.AudioResampler(format="s16", layout="mono", rate=16000), secs * 16000, []
    with av.open(src) as c:
        for f in c.decode(audio=0):
            for g in r.resample(f):
                x = g.to_ndarray().reshape(-1)[:left]; buf.append(x.tobytes()); left -= len(x)
            if left <= 0: break
    with wave.open(dst + ".part", "wb") as o:
        o.setnchannels(1); o.setsampwidth(2); o.setframerate(16000); o.writeframes(b"".join(buf))
    os.replace(dst + ".part", dst)
conv(os.path.join(A, "lv.mp3"), os.path.join(A, "speech.wav"), 60)
conv(os.path.join(A, "carol.mp3"), os.path.join(A, "song.wav"), 90)
conv(os.path.join(A, "jfk.flac"), os.path.join(A, "jfk.wav"), 30)
'@
$job = @'
# Timing and word check of `ail-llm whisper --gpu` against our CPU path and openai-whisper on CUDA. See pc-3070.ps1.
import difflib, json, os, re, shutil, subprocess, sys, threading, time, wave
import psutil
W, EXE = sys.argv[1], sys.argv[2]
RES = os.path.join(W, "results-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())); os.makedirs(RES)
OUT = os.path.join(RES, "result.md")
M, A = os.path.join(W, "model"), os.path.join(W, "audio")
HOSTS = os.environ.get("JOB_HOSTS", "cuda vulkan").split()
CLIPS = os.environ.get("JOB_CLIPS", "jfk speech song").split()
REPS = int(os.environ.get("JOB_REPS", "2"))
REFDEV = os.environ.get("JOB_REF", "cuda")
T0, LIMIT = time.time(), float(os.environ.get("JOB_MINUTES", "35")) * 60
bad = []

def put(s=""):
    print(s, flush=True)
    with open(OUT, "a", encoding="utf-8") as f: f.write(s + "\n")

SMI = shutil.which("nvidia-smi")
def smi(q):
    try: return subprocess.run([SMI, "--query-gpu=" + q, "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception: return ""
def vram():
    s = smi("memory.used").splitlines() if SMI else []
    return int(s[0]) if s and s[0].isdigit() else 0

def run(cmd, tag, env=None, limit=600):
    """Runs one command: (exit code, wall s, peak MB of the process and its children, MB of GPU memory above the start)."""
    e = dict(os.environ); e.update(env or {})
    base, peak, gpu, done = vram(), [0], [0], threading.Event()
    def watch_gpu():
        while not done.wait(0.25): gpu[0] = max(gpu[0], vram())
    with open(os.path.join(RES, tag + ".out"), "wb") as o, open(os.path.join(RES, tag + ".err"), "wb") as er:
        t = time.perf_counter()
        p = subprocess.Popen(cmd, stdout=o, stderr=er, stdin=subprocess.DEVNULL, env=e)
        if SMI: threading.Thread(target=watch_gpu, daemon=True).start()
        q = psutil.Process(p.pid)
        while p.poll() is None:
            try:
                mb = 0
                for x in [q] + q.children(recursive=True):
                    i = x.memory_info(); mb += getattr(i, "peak_wset", i.rss)
                peak[0] = max(peak[0], mb)
            except psutil.Error: pass
            if time.perf_counter() - t > limit: p.kill(); p.wait(); put(f"  {tag}: stopped after {limit} s"); break
            time.sleep(0.01)
        wall = time.perf_counter() - t
    done.set()
    return p.returncode, wall, peak[0] >> 20, max(0, gpu[0] - base)

def text(tag, ext): return open(os.path.join(RES, tag + ext), encoding="utf-8", errors="replace").read()
def words(tag):
    d = json.loads(text(tag, ".out"))
    return [(w[0].strip(), w[1], w[2], w[3]) for s in d["segments"] for w in s["words"]]
def compare(a, b, what):
    try: wa, wb = words(a), words(b)
    except Exception as x: put(f"  {what}: cannot compare ({x!r})"); return False
    m = difflib.SequenceMatcher(a=[w[0] for w in wa], b=[w[0] for w in wb], autojunk=False).get_matching_blocks()
    pairs = [(wa[x.a + k], wb[x.b + k]) for x in m for k in range(x.size)]
    dt = [max(abs(p[1] - q[1]), abs(p[2] - q[2])) for p, q in pairs]
    pr = max((abs(p[3] - q[3]) for p, q in pairs), default=0)
    ident = len(wa) == len(wb) == len(pairs) > 0 and all(d < 1e-6 for d in dt)
    put(f"  {what}: words {len(wa)} and {len(wb)}, {len(pairs)} the same; times equal {sum(d < 1e-6 for d in dt)}/{len(dt)}, "
        f"largest difference {max(dt, default=0):.2f} s; probability {pr:.1e}{' [same words and times]' if ident else ''}")
    return ident

def ours(tag, clip, *opts, env=None, limit=600):
    cmd = [EXE, "whisper", M, os.path.join(A, clip + ".wav"), "--vocab", os.path.join(M, "multilingual.tiktoken"),
           "--words", "--json", "--hallucination-silence", "2.0", "--language", "en", "--no-condition", *opts]
    rc, wall, mb, gm = run(cmd, tag, dict(env or {}, AIL_LLM_WHISPER_PROF="1"), limit)
    err = text(tag, ".err"); s = [l for l in err.splitlines() if l.startswith("whisper: ")]
    put(f"- {tag}: {wall:.2f} s wall, peak {mb} MB, GPU memory +{gm} MB{'' if rc == 0 else f', EXIT {rc}'}; {s[-1] if s else 'no timing line'}; decodes {err.count('decoder ms')}")
    for l in err.splitlines():
        if l.startswith("whisper --gpu") or "on the CPU" in l: put("    " + l)
    if rc != 0: put("    " + " / ".join(err.splitlines()[-4:]))
    return rc == 0 and "this window on the CPU" not in err

REF = r'''
import sys, time, json, wave
t0 = time.perf_counter()
import numpy as np, torch, whisper
dev, root, nofb, out = sys.argv[1], sys.argv[2], sys.argv[3] == "1", []
m = whisper.load_model("turbo", device=dev, download_root=root)
sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
sync(); t1 = time.perf_counter(); enc = [0.0, 0]
f0 = m.encoder.forward
def f(x):
    sync(); t = time.perf_counter(); y = f0(x); sync(); enc[0] += time.perf_counter() - t; enc[1] += 1; return y
m.encoder.forward = f
for path in sys.argv[4:]:
    w = wave.open(path); a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0
    o = dict(temperature=0.0) if nofb else {}
    enc[:] = [0.0, 0]; sync(); t = time.perf_counter()
    r = m.transcribe(a, language="en", word_timestamps=True, condition_on_previous_text=False, no_speech_threshold=None,
                     hallucination_silence_threshold=2.0, fp16=dev == "cuda", **o)
    sync(); t2 = time.perf_counter()
    print(f"ref: load {1e3 * (t1 - t0):.0f} ms, transcribe {1e3 * (t2 - t):.0f} ms, encode {1e3 * enc[0]:.0f} in {enc[1]} calls", file=sys.stderr)
if dev == "cuda": print(f"ref: torch {torch.__version__}, peak allocated {torch.cuda.max_memory_allocated() >> 20} MB", file=sys.stderr)
json.dump({"segments": [{"words": [[w["word"], w["start"], w["end"], w["probability"]] for w in s.get("words", [])]} for s in r["segments"]]}, sys.stdout)
'''
open(os.path.join(RES, "ref.py"), "w").write(REF)
def ref(tag, *clips, nofb=False):
    rc, wall, mb, gm = run([sys.executable, os.path.join(RES, "ref.py"), REFDEV, os.path.join(W, "ref-model"), "1" if nofb else "0",
                            *[os.path.join(A, c + ".wav") for c in clips]], tag, {"PYTHONIOENCODING": "utf-8"}, 900)
    put(f"- {tag}: {wall:.2f} s wall, peak {mb} MB, GPU memory +{gm} MB{'' if rc == 0 else f', EXIT {rc}'}")
    for l in text(tag, ".err").splitlines()[-6:] if rc else [l for l in text(tag, ".err").splitlines() if l.startswith("ref:")]: put("    " + l)
    return rc == 0

def late(what):
    if time.time() - T0 < LIMIT: return False
    put(f"- SKIPPED for time: {what}"); return True
def host(h, **kw): return dict(kw, AIL_GPU=h)

put("# whisper --gpu on " + (smi("name,driver_version") if SMI else "no nvidia-smi") + ", " + time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()))
put(f"{sys.platform}, {psutil.cpu_count(False)} cores, load {psutil.cpu_percent(1.0):.0f}%, GPU in use {smi('utilization.gpu') if SMI else ''}%, {vram()} MB; ail-llm {os.environ.get('JOB_HEAD', '?')}")
for c in CLIPS:
    with wave.open(os.path.join(A, c + ".wav")) as w: put(f"- {c}: {w.getnframes() / w.getframerate():.1f} s")

put("\n## the words: every form against our CPU path, no fallback")
for c in CLIPS: ours(f"cpu-{c}", c, "--no-fallback")
FORMS = [(h, n, host(h, **e)) for h in HOSTS for n, e in
         (("default", {}), ("half", {"AIL_LLM_WHISPER_GPU_W": "half"}), ("f32", {"AIL_LLM_WHISPER_GPU_W": "f32"}), ("flash", {"AIL_LLM_WHISPER_GPU_ATT": "flash"}))]
works = []
for h, n, e in FORMS:
    if late(f"{h} {n}"): continue
    t = f"{h}-{n}-{CLIPS[0]}"
    ok = ours(t, CLIPS[0], "--gpu", "--no-fallback", env=dict(e, AIL_LLM_WHISPER_GPU_CHECK="1"))
    ok = ok and compare(t, f"cpu-{CLIPS[0]}", f"{h} {n} against our CPU path")
    if ok: works.append((h, n, e))
    elif n == "default": bad.append(f"{h} default on {CLIPS[0]}")
put("(the check runs the CPU encoder too: no timings from these)")

put("\n## one window, warm: three runs each")
best = {}
for h, n, e in works:
    for i in range(3):
        if late(f"{h} {n} timing"): break
        t = f"{h}-{n}-t{i + 1}"; ours(t, CLIPS[0], "--gpu", "--no-fallback", env=e)
        m = re.search(r"encode (\d+)", text(t, ".err").split("whisper: ")[-1])
        if m: best[(h, n)] = min(best.get((h, n), 1 << 30), int(m[1]))
put("fastest encode, ms: " + ", ".join(f"{h} {n} {v}" for (h, n), v in best.items()))

put("\n## longer clips")
for h in HOSTS:
    forms = sorted((v, n) for (g, n), v in best.items() if g == h)
    pick = ["default"] + ([forms[0][1]] if forms and forms[0][1] != "default" else [])
    for n in [x for x in pick if (h, x) in best]:
        e = next(x[2] for x in works if x[:2] == (h, n))
        for c in CLIPS[1:]:
            if late(f"{h} {n} {c}"): continue
            t = f"{h}-{n}-{c}"
            if not (ours(t, c, "--gpu", "--no-fallback", env=e) and compare(t, f"cpu-{c}", f"{h} {n} against our CPU path")): bad.append(f"{h} {n} on {c}")
            for i in range(REPS): ours(f"{t}-fb{i + 1}", c, "--gpu", env=e)

put(f"\n## openai-whisper on {REFDEV}, 16-bit (each clip's transcribe line follows; the first call of a process warms up)")
if not ref("ref-warm", CLIPS[0]): bad.append("the reference did not run")
for c in CLIPS:
    if late(f"reference {c}"): continue
    if ref(f"ref-{c}", c, nofb=True) and HOSTS and (HOSTS[0], "default") in best and os.path.exists(os.path.join(RES, f"{HOSTS[0]}-default-{c}.out")):
        compare(f"{HOSTS[0]}-default-{c}", f"ref-{c}", "ours against openai-whisper (not in the verdict)")
if not late("reference with fallback"): ref("ref-fb", CLIPS[0], CLIPS[0], CLIPS[0], *CLIPS[1:], *CLIPS[1:])
if not best: bad.append("no GPU form ran")
put(f"\n{time.time() - T0:.0f} s in all")
put("PASS" if not bad else "FAIL: " + "; ".join(bad))
put("result: " + OUT)
sys.exit(0 if not bad else 1)
'@
Write-Py 'prep.py' $prep
Write-Py 'job.py' $job

if ($Part -ne 'time') {
    if ((Get-PSDrive E).Free -lt 20GB) { Fail 'under 20 GB free on E:' }
    if (-not (Test-Path (Join-Path $src '.git'))) { Step 'clone' 'git' @('clone', '-q', 'https://github.com/kksimp/Ail-LLM', "`"$src`"") $Work }
    Step 'fetch' 'git' @('fetch', '-q', 'origin', $Branch) $src
    Step 'checkout' 'git' @('checkout', '-q', '--detach', $Head) $src
    Step 'build' 'powershell' @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', 'run.ps1', 'build') $src
    $hf = 'https://huggingface.co/mlx-community/whisper-large-v3-turbo/resolve/main'
    Get-File "$hf/config.json" (Join-Path $Work 'model\config.json')
    Get-File "$hf/weights.safetensors" (Join-Path $Work 'model\weights.safetensors')
    Get-File 'https://raw.githubusercontent.com/openai/whisper/main/whisper/assets/multilingual.tiktoken' (Join-Path $Work 'model\multilingual.tiktoken')
    Get-File 'https://raw.githubusercontent.com/openai/whisper/main/tests/jfk.flac' (Join-Path $Work 'audio\jfk.flac')
    Get-File 'https://archive.org/download/count_monte_cristo_0711_librivox/count_of_monte_cristo_001_dumas_64kb.mp3' (Join-Path $Work 'audio\lv.mp3')
    Get-File 'https://archive.org/download/christmascarols_2015_1512_librivox/ccc15_03_gotellonmountain_64kb.mp3' (Join-Path $Work 'audio\carol.mp3')
    $uv = Join-Path $Work 'tools\uv.exe'
    if (-not (Test-Path $uv)) {
        $zip = Join-Path $Work 'tools\uv.zip'
        Get-File 'https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-pc-windows-msvc.zip' $zip
        Expand-Archive $zip (Join-Path $Work 'tools') -Force
    }
    if (-not (Test-Path $py)) { Step 'venv' $uv @('venv', '-p', '3.12', "`"$(Join-Path $Work 'venv')`"") $Work }
    Step 'pip-torch' $uv @('pip', 'install', '-p', "`"$py`"", 'torch==2.16.0', '--index-url', 'https://download.pytorch.org/whl/cu132') $Work
    Step 'pip' $uv @('pip', 'install', '-p', "`"$py`"", 'openai-whisper==20250625', 'psutil', 'av', 'numpy') $Work
    Step 'cuda' $py @('-c', '"import torch,sys; print(torch.__version__, torch.cuda.is_available()); sys.exit(0 if torch.cuda.is_available() else 1)"') $Work
    Step 'reference-model' $py @('-c', "`"import whisper; whisper._download(whisper._MODELS['turbo'], r'$(Join-Path $Work 'ref-model')', False)`"") $Work
    Step 'clips' $py @("`"$(Join-Path $Work 'prep.py')`"", "`"$(Join-Path $Work 'audio')`"") $Work
    if ($Part -eq 'setup') { Write-Host 'PASS (setup)'; exit 0 }
}
if (-not (Test-Path $Exe)) { Fail "no $Exe : run -Part setup first" }
if (-not (Test-Path $py)) { Fail 'no Python environment: run -Part setup first' }
$env:JOB_HEAD = $Head
# Errors in stderr are the job's own business from here on; its exit code is the verdict.
$ErrorActionPreference = 'Continue'
& $py (Join-Path $Work 'job.py') $Work $Exe
exit $LASTEXITCODE
