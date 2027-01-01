# One entry point for Windows (the twin of run.sh). From the repository root:
#
#   .\run.ps1 build                         build only
#   .\run.ps1 MODEL "prompt" [options]      generate (-n N, --chat, --sample, --stop...; see docs/USAGE.md)
#   .\run.ps1 tokenize MODEL FILE           print token ids
#   .\run.ps1 templatecheck [MODEL]...      chat template engine against jinja2 (and llama-server with $env:LLAMA_SERVER)
#   .\run.ps1 serve MODEL [--http ADDR] ... resident engine: JSON lines on stdin/stdout
#   .\run.ps1 chat                          the chat window (std.app; builds AIL's app host on first use)
#   .\run.ps1 chat-shots [DIR]              the window's demo states as PNGs (no model needed)
#   .\run.ps1 samebits [MODEL_DIR]          same-bits test: hashes of logits and tokens, equal on every machine
#   .\run.ps1 prefixcheck [MODEL...]        prefix files (recurrent states too) against fresh runs
#   .\run.ps1 trace MODEL_DIR               keystroke trace: prefix reuse against fresh runs
#   .\run.ps1 kvcheck [MODEL] [...]          --kv i8 forms against f16 (tools\kvcheck.py; no peak memory on Windows)
#   .\run.ps1 draftbench MODEL [N] [...]    drafts on against --no-lookup, 14 editor prompts
#   .\run.ps1 defaultbench MODEL.gguf [N] [...]  default decode against --no-lookup, llama.cpp and llama-lookup
#   .\run.ps1 attbench MODEL [ROUNDS]       CPU prompt attention, exact against AIL_LLM_CPU_ATT=f32
#   .\run.ps1 check MODEL                   compare with the NumPy reference (tools\check.py)
#   .\run.ps1 tokcheck MODEL...             token ids against llama.cpp's (GGUF) or Hugging Face's (tools\tokcheck.py)
#   .\run.ps1 bench-setup                  fetch llama.cpp's Windows builds (cpu, vulkan, cuda) and a Q4_K_M GGUF file
#   .\run.ps1 bench [MODEL] [N] [PROMPT]    race against llama.cpp (tools\bench\bench.py), on bench-setup's files by default
#
# MODEL is an MLX model directory or a .gguf file. It builds ail-llm with the AIL commit pinned in .ail-version
# (cloned into .ail-src on first use; AIL's own ail.ps1 fetches and checks its seed). Set $env:AIL to an ail.ps1
# you already have. The python tools need Python 3 on PATH (`py -3` or `python`).
#   .\run.ps1 --accel ...                  any of these with the GPU build (CUDA or Vulkan): build\ail-llm-accel.exe
# If scripts are blocked: powershell -ExecutionPolicy Bypass -File .\run.ps1 build
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
Set-Location $PSScriptRoot
$pin = (Get-Content .ail-version -Raw).Trim()
$exe = 'build\ail-llm.exe'
# --accel first: the GPU build (build\ail-llm-accel.exe), AIL's `accel` offload of the matrix kernels in their GPU
# shape, on CUDA or Vulkan (AIL seed 12.04b on); `check` then compares within a margin, as on macOS.
$accel = $false
$argv = @($args)
if ($argv.Count -gt 0 -and $argv[0] -eq '--accel') {
    $accel = $true
    $exe = 'build\ail-llm-accel.exe'
    $env:AIL_LLM_ACCEL = '1'
    $argv = @($argv | Select-Object -Skip 1)
}

function Fail([string]$m) { [Console]::Error.WriteLine("run.ps1: $m"); exit 2 }

# The pinned AIL source in .ail-src. The build needs it even with $env:AIL set: the checker-guided
# mode (--check-guided) links the compiler's `guide` module from it (src/ail.pkg).
function Ail-Src {
    if (-not (Test-Path .ail-src\.git)) {
        git clone -q https://github.com/kksimp/ail .ail-src
        if ($LASTEXITCODE -ne 0) { Fail 'git clone of kksimp/ail failed' }
    }
    $head = (git -C .ail-src rev-parse HEAD).Trim()
    if ($head -ne $pin) {
        git -C .ail-src fetch -q origin
        git -C .ail-src checkout -q $pin
        if ($LASTEXITCODE -ne 0) { Fail "cannot check out AIL $pin" }
    }
}

# build\guide-lite: level 1 of the compiler's guide for --check-guided, as run.sh's guide_lite makes it.
function Guide-Lite {
    $g = '.ail-src\compiler\guide'
    $out = 'build\guide-lite'
    $pkg = Join-Path $out 'ail.pkg'
    if ((Test-Path $pkg) -and ((Get-Item $pkg).LastWriteTime -gt (Get-Item .ail-version).LastWriteTime) -and ((Get-Item $pkg).LastWriteTime -gt (Get-Item $PSCommandPath).LastWriteTime)) { return }
    New-Item -ItemType Directory -Force $out | Out-Null
    foreach ($f in 'chart.ail', 'grammar.ail', 'grammar_text.ail') { Copy-Item (Join-Path $g $f) $out -Force }
    $lines = Get-Content (Join-Path $g 'guide.ail') | Where-Object {
        $_ -ne 'use load' -and $_ -notmatch '## The prelude and standard types the checks load' -and $_ -notmatch 'cache load\.LoadCache' -and $_ -notmatch 'cache: load\.new_cache\(\),'
    } | ForEach-Object { if ($_ -eq 'use syntax') { 'use ailc.syntax' } else { $_ } }
    [IO.File]::WriteAllText((Join-Path $PWD (Join-Path $out 'guide.ail')), (($lines -join "`n") + "`n"))
    [IO.File]::WriteAllText((Join-Path $PWD $pkg), "package ailguide`ndep ailc path ../../.ail-src/compiler caps fs,env,proc,clock,random`n")
}

function Ail-Bin {
    if ($env:AIL) { return $env:AIL }
    Ail-Src
    return (Join-Path $PWD '.ail-src\ail.ps1')
}

function Build {
    New-Item -ItemType Directory -Force build | Out-Null
    Ail-Src
    Guide-Lite
    $stale = -not (Test-Path $exe)
    if (-not $stale) {
        $t = (Get-Item $exe).LastWriteTime
        if ((Get-Item .ail-version).LastWriteTime -gt $t) { $stale = $true }
        elseif ((Get-Item $PSCommandPath).LastWriteTime -gt $t) { $stale = $true }
        elseif ((Get-Item src\ail.pkg).LastWriteTime -gt $t) { $stale = $true }
        elseif (Get-ChildItem -Recurse src -Filter *.ail | Where-Object { $_.LastWriteTime -gt $t } | Select-Object -First 1) { $stale = $true }
    }
    if ($stale) {
        if ($accel) { $env:AIL_ACCEL = '1' } else { Remove-Item Env:AIL_ACCEL -ErrorAction SilentlyContinue }
        $ail = Ail-Bin
        # --gc default: see run.sh (the low-pause collector's barriers slow decode)
        & powershell -NoProfile -ExecutionPolicy Bypass -File $ail build --gc default src/main.ail -o ($exe -replace '\\', '/')
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $exe)) { Fail 'build failed' }
    }
}

function Python {
    foreach ($c in @(@('py', '-3'), @('python3'), @('python'))) {
        if (Get-Command $c[0] -ErrorAction SilentlyContinue) {
            $extra = @($c | Select-Object -Skip 1)
            & $c[0] @($extra + '--version') *> $null
            if ($LASTEXITCODE -eq 0) { return $c }
        }
    }
    Fail 'this command needs Python 3 (install it from python.org or `winget install Python.Python.3.12`)'
}

function Run-Py([string]$script, $rest) {
    $py = Python
    $pyArgs = @($py | Select-Object -Skip 1)
    & $py[0] @($pyArgs + $script + $rest)
    exit $LASTEXITCODE
}

$cmd = if ($argv.Count -gt 0) { [string]$argv[0] } else { '' }
$rest = @($argv | Select-Object -Skip 1)

switch ($cmd) {
    { $_ -in '', '-h', '--help' } { Get-Content $PSCommandPath | Select-Object -Skip 1 -First 18; exit 0 }
    'build' { Build; [Console]::Error.WriteLine("built $exe"); exit 0 }
    'samebits' { Build; Run-Py 'tools/samebits.py' (@($exe) + $rest) }
    'prefixcheck' { Build; Run-Py 'tools/prefixcheck.py' (@($exe) + $rest) }
    'trace' { Build; Run-Py 'tools/trace.py' (@($exe) + $rest) }
    'kvcheck' { Build; Run-Py 'tools/kvcheck.py' (@($exe) + $rest) }
    'check' { Build; Run-Py 'tools/check.py' $rest }
    'templatecheck' { Build; Run-Py 'tools/chat/check.py' (@($exe) + $rest) }
    'tokcheck' { Build; Run-Py 'tools/tokcheck.py' $rest }
    'bench-setup' { & powershell -NoProfile -ExecutionPolicy Bypass -File tools\bench\get-llama.ps1; exit $LASTEXITCODE }
    'bench' {
        Build
        # With no LLAMA_BUILDS / LLAMA_CLI given, race the builds .\run.ps1 bench-setup fetched, on its GGUF file
        # (and ail-llm runs that same file when no MODEL is named).
        $deps = 'build\bench-deps'
        if (-not $env:LLAMA_BUILDS -and -not $env:LLAMA_CLI -and (Test-Path $deps)) {
            $b = @()
            foreach ($f in 'cpu', 'vulkan', 'cuda') {
                $c = Get-ChildItem -Recurse "$deps\llama-$f" -Filter llama-completion.exe -ErrorAction SilentlyContinue | Select-Object -First 1
                if (-not $c) { $c = Get-ChildItem -Recurse "$deps\llama-$f" -Filter llama-cli.exe -ErrorAction SilentlyContinue | Select-Object -First 1 }
                if ($c) { $b += "$f=$($c.FullName)" }
            }
            $env:LLAMA_BUILDS = $b -join ';'
        }
        # llama.cpp runs the MODEL given when it is a GGUF file, else bench-setup's file.
        if (-not $env:GGUF) {
            if ($rest.Count -gt 0 -and $rest[0] -like '*.gguf') { $env:GGUF = $rest[0] }
            elseif (Test-Path "$deps\qwen2.5-coder-1.5b-instruct-q4_k_m.gguf") { $env:GGUF = (Resolve-Path "$deps\qwen2.5-coder-1.5b-instruct-q4_k_m.gguf").Path }
        }
        if ($rest.Count -eq 0 -or $rest[0] -match '^\d+$') {
            if (-not $env:GGUF) { Fail 'usage: .\run.ps1 bench MODEL [N] [PROMPT_FILE] (or run .\run.ps1 bench-setup first)' }
            $rest = @($env:GGUF) + $rest
        }
        Run-Py 'tools/bench/bench.py' (@('--bin', $exe) + $rest)
    }
    'attbench' {
        Build
        if ($rest.Count -lt 1) { Fail 'usage: .\run.ps1 attbench MODEL [ROUNDS]' }
        Run-Py 'tools/bench/attbench.py' (@('--bin', $exe) + $rest)
    }
    'draftbench' {
        Build
        if ($rest.Count -lt 1) { Fail 'usage: .\run.ps1 draftbench MODEL [N] [--reps R] [--act 8]' }
        $model = $rest[0]; $more = @($rest | Select-Object -Skip 1); $n = '120'
        if ($more.Count -gt 0 -and $more[0] -match '^\d+$') { $n = $more[0]; $more = @($more | Select-Object -Skip 1) }
        Run-Py 'tools/draftbench/draftbench.py' (@($exe, $model, '-n', $n) + $more)
    }
    'defaultbench' {
        Build
        if ($rest.Count -lt 1) { Fail 'usage: .\run.ps1 defaultbench MODEL.gguf [N] [--reps R] [--llama DIR] [-- --act 8]' }
        $model = $rest[0]; $more = @($rest | Select-Object -Skip 1); $n = '128'
        if ($more.Count -gt 0 -and $more[0] -match '^\d+$') { $n = $more[0]; $more = @($more | Select-Object -Skip 1) }
        Run-Py 'tools/draftbench/defaultbench.py' (@($exe, $model, '-n', $n) + $more)
    }
    { $_ -in 'chat', 'chat-shots' } {
        # The chat window (src\chat_main.ail), drawn by AIL's Windows app host
        # (tools\app-host\windows, built with the .NET Framework's csc.exe on first use).
        # chat-shots [DIR] writes each demo state to DIR\STATE.png (default build\shots), no model needed.
        Build
        $ail = Ail-Bin
        $root = Split-Path -Parent $ail
        $chat = 'build\ail-llm-chat.exe'
        $stale = -not (Test-Path $chat)
        if (-not $stale) {
            $t = (Get-Item $chat).LastWriteTime
            if ((Get-Item .ail-version).LastWriteTime -gt $t) { $stale = $true }
        elseif ((Get-Item $PSCommandPath).LastWriteTime -gt $t) { $stale = $true }
        elseif ((Get-Item src\ail.pkg).LastWriteTime -gt $t) { $stale = $true }
            elseif (Get-ChildItem -Recurse src\chat, src\chat_main.ail | Where-Object { $_.LastWriteTime -gt $t } | Select-Object -First 1) { $stale = $true }
        }
        if ($stale) {
            & powershell -NoProfile -ExecutionPolicy Bypass -File $ail build --gc default src/chat_main.ail -o $chat
            if ($LASTEXITCODE -ne 0 -or -not (Test-Path $chat)) { Fail 'the chat window did not build' }
        }
        & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'tools\app-host\windows\run.ps1')
        if ($LASTEXITCODE -ne 0) { Fail 'the app host did not build' }
        $env:AIL_ROOT = $root
        if (-not $env:AIL_APP_ICON) { $env:AIL_APP_ICON = (Resolve-Path 'assets\chat-icon-256.png').Path }
        $env:AIL_APP_HOST = Join-Path $root 'tools\app-host\windows\build\AILAppHost.exe'
        $engine = (Resolve-Path $exe).Path
        if ($cmd -eq 'chat-shots') {
            $dir = if ($rest.Count -gt 0) { $rest[0] } else { 'build\shots' }
            New-Item -ItemType Directory -Force $dir | Out-Null
            $dir = (Resolve-Path $dir).Path
            if (-not $env:AIL_APP_SIZE) { $env:AIL_APP_SIZE = '1280x820' }
            $env:AIL_APP_SHOT_EXIT = '1'
            foreach ($s in 'welcome', 'chat', 'streaming', 'advanced', 'models', 'loops', 'settings', 'thinking', 'thoughts', 'shared') {
                $png = Join-Path $dir "$s.png"
                Remove-Item $png -ErrorAction SilentlyContinue
                $env:AIL_LLM_CHAT_DEMO = $s
                $env:AIL_APP_SHOT = $png
                $p = Start-Process -FilePath $chat -ArgumentList @('--engine', $engine, '--ail', $ail) -PassThru -WindowStyle Hidden
                for ($i = 0; $i -lt 60 -and -not (Test-Path $png); $i++) { Start-Sleep -Milliseconds 500 }
                if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue }
                if (Test-Path $png) { Write-Output $png } else { [Console]::Error.WriteLine("chat-shots: no picture for $s") }
            }
            exit 0
        }
        & $chat --engine $engine --ail $ail @rest
        exit $LASTEXITCODE
    }
    { $_ -in 'align', 'replay' } { Fail "$_ is for the macOS GPU forms; use ./run.sh there" }
    default {
        Build
        & $exe @argv
        exit $LASTEXITCODE
    }
}
