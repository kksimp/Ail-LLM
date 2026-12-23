# F16 / BF16 prompts on native Windows (Ryzen 9 5900X): main, Ail-LLM PR 654, 654 + AIL PR 3090's kernel, llama.cpp.
# Run from anywhere (Windows PowerShell 5 or pwsh):
#   powershell -NoProfile -ExecutionPolicy Bypass -File f16.ps1 [-Models a.gguf,b.gguf] [-Reps 5] [-Threads 1,8,12] [-LlamaBench path]
# Four builds in E:\AIL\f16pp, one after the other: $Main, $Commit, then with the F16 kernel of AIL $Kernel put on the
# pinned AIL (two files and three lines in the run's own .ail-src, put back after): $Commit with HALF32_CHUNK_COLS
# 16384 (both) and $Main (kern).
# Models: the Qwen2.5 1.5B F16 .gguf and any BF16 .gguf of 1-4 GB under E:\AIL\models (or -Models). Runs interleaved.
# Installs nothing, deletes nothing outside its folder. Writes E:\AIL\f16pp\f16pp-STAMP.md and prints it.
param(
    [string[]]$Models = @(),
    [int]$Reps = 5,
    [int[]]$Threads = @(1, 8, 12),
    [string]$Branch = 'claude/project-thread-8camsg',
    [string]$Commit = 'd52e3438fe39514cb73fd28e4f3e2eb41456856b',
    [string]$Main = '13e2990e9e88e447a47a98b83d812a92994481fe',
    [string]$Kernel = 'dc68d0ce621d2d16070e0b243e5e9fa583b15487',
    [string]$LlamaBench = '',
    [string]$Work = 'E:\AIL\f16pp'
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
New-Item -ItemType Directory -Force $Work | Out-Null
# The build cache and temporary files stay off C:.
New-Item -ItemType Directory -Force 'E:\AIL\ail-cache', 'E:\AIL\tmp' | Out-Null
$env:AIL_CACHE_DIR = 'E:\AIL\ail-cache'; $env:TEMP = 'E:\AIL\tmp'; $env:TMP = 'E:\AIL\tmp'
$stamp = Get-Date -Format 'yyyyMMdd-HHmm'
$md = Join-Path $Work "f16pp-$stamp.md"
$log = Join-Path $Work "f16pp-$stamp.log"
function Say([string]$s) { Write-Host "[f16pp] $s"; Add-Content $log "# $s" }
function Put([string]$s) { Add-Content $md $s; Write-Host $s }

if ($Models.Count -eq 0) {
    $all = Get-ChildItem 'E:\AIL\models' -Filter '*.gguf' -ErrorAction SilentlyContinue
    $Models = @()
    $q = $all | Where-Object { $_.Name -match 'qwen' -and $_.Name -match '1\.5b' -and $_.Name -match '(fp16|[^b]f16)' -and $_.Name -notmatch 'coder' } | Select-Object -First 1 -ExpandProperty FullName
    if ($q) { $Models += $q }
    $b = $all | Where-Object { $_.Name -match 'bf16' -and $_.Length -gt 1GB -and $_.Length -lt 4GB } | Sort-Object Length | Select-Object -First 1 -ExpandProperty FullName
    if ($b) { $Models += $b }
    if ($Models.Count -eq 0) { throw 'no Qwen 1.5B F16 .gguf under E:\AIL\models (-Models)' }
}
if (-not $LlamaBench) {
    $LlamaBench = Get-ChildItem -Recurse 'E:\AIL' -Filter 'llama-bench.exe' -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -notmatch 'cuda|vulkan' } | Select-Object -First 1 -ExpandProperty FullName
}

# --- Build. git writes progress to stderr: run it with Stop off.
$ErrorActionPreference = 'Continue'
$src = Join-Path $Work 'Ail-LLM'
if (-not (Test-Path (Join-Path $src '.git'))) { git clone -q https://github.com/kksimp/Ail-LLM $src 2>&1 | Out-Null }
Set-Location $src
git fetch -q origin 2>&1 | Out-Null
function Build([string]$c, [string]$tag) {
    $ErrorActionPreference = 'Continue'
    git checkout -q -f --detach $c 2>&1 | Out-Null
    $got = (git rev-parse HEAD)
    if ($got -ne $c) { throw "checked out $got, wanted $c" }
    # A run that stopped half way may have left the kernel changed.
    if ((Test-Path .ail-src\.git) -and ($tag -eq 'main' -or $tag -eq 'new')) { git -C .ail-src checkout -q HEAD -- compiler 2>&1 | Out-Null }
    if ($tag -eq 'both') {
        # .ail-src is at the pin (the build before this one put it there), so run.ps1 leaves the changed file alone.
        git -C .ail-src fetch -q origin claude/project-thread-8camsg 2>&1 | Out-Null
        git -C .ail-src checkout -q $Kernel -- compiler/rt/native/nn32.ail compiler/x64/kernels_s32.ail 2>&1 | Out-Null
        if (-not (Select-String -Quiet -Path .ail-src\compiler\rt\native\nn32.ail -Pattern 'fn s32_keys')) { throw 'the AIL kernel change is not in .ail-src' }
        $kf = Join-Path $src '.ail-src\compiler\x64\kernels.ail'
        $kt = [IO.File]::ReadAllText($kf)
        $old = '"rt.vec_s32x4" => gen_s32_kernel(mut a)'
        if (-not $kt.Contains($old)) { throw 'the kernel line is not in kernels.ail' }
        $k2 = $kt.Replace($old, '"rt.vec_s32x4" => gen_s32_kernel(mut a, 2)' + "`n        " + '"rt.vec_s32x4h" => gen_s32_kernel(mut a, 0)' + "`n        " + '"rt.vec_s32x4b" => gen_s32_kernel(mut a, 1)')
        [IO.File]::WriteAllText($kf, $k2, (New-Object System.Text.UTF8Encoding($false)))
        $hf = Join-Path $src 'src\llm\half32.ail'
        $ht = [IO.File]::ReadAllText($hf)
        $h2 = $ht.Replace('HALF32_CHUNK_COLS := 4096', 'HALF32_CHUNK_COLS := 16384')
        if ($h2 -eq $ht) { throw 'HALF32_CHUNK_COLS not found' }
        [IO.File]::WriteAllText($hf, $h2, (New-Object System.Text.UTF8Encoding($false)))
    }
    Remove-Item -Force -ErrorAction SilentlyContinue build\ail-llm.exe
    $bl = Join-Path $Work "build-$tag-$stamp.log"
    & powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 build *> $bl
    $ErrorActionPreference = 'Stop'
    if (-not (Test-Path 'build\ail-llm.exe')) { Get-Content $bl -Tail 30; throw "build of $tag failed" }
    $to = Join-Path $Work "ail-llm-$tag.exe"
    Copy-Item -Force 'build\ail-llm.exe' $to
    $to
}
$ExeMain = Build $Main 'main'
$ExeNew = Build $Commit 'new'
$ExeBoth = Build $Commit 'both'
$ExeKern = Build $Main 'kern'
$ErrorActionPreference = 'Continue'
git -C .ail-src checkout -q HEAD -- compiler 2>&1 | Out-Null
$ErrorActionPreference = 'Stop'
$sha = $Commit
$AilCommit = (Get-Content (Join-Path $src '.ail-version') -Raw).Trim()

$text = @'
The harbour town woke slowly that autumn. Fishing boats came in before dawn, their decks stacked with crates of mackerel and herring, and the gulls followed them past the breakwater in a loud white cloud. On the quay, the auction house opened its shutters at six, and buyers from the inland markets argued over prices while the ice machines hummed behind them. By eight the cafes were full of people reading the morning papers, which that week were mostly about the new railway line, the price of diesel and a dispute between the council and the ferry company over the timetable for the winter months.
Further up the hill, the old school had been turned into a library and a small museum. Its collection was modest: a few ship models, a wall of photographs from the great storm of the last century, the logbooks of the lifeboat station and a cabinet of instruments that nobody could quite identify. Volunteers ran it on weekdays, and the most popular exhibit was a map of the coast drawn by a lighthouse keeper who had spent forty years measuring the tides and recording every wreck he saw.
In the evenings the town changed again. Lights came on along the promenade, the fish restaurants set out their tables, and a brass band practised in the hall behind the church. Visitors walked out to the end of the pier to watch the sun go down over the islands, and the locals complained, as they always did, that the summer people had stayed too long. Yet everyone agreed that the season had been a good one, better than the year before, and that the town would need every bit of that money once the gales arrived and the roads to the north were closed by snow.
The council met on Thursday to discuss the harbour wall. Engineers had found cracks in the older section, and repairs would take most of the winter. Some members wanted to raise the harbour dues to pay for it; others argued that the boats could not afford another increase after a difficult year. The meeting ran late, and in the end they agreed only to ask for more estimates and to meet again in a month.
'@
$pf = Join-Path $Work 'prompt.txt'
[IO.File]::WriteAllText($pf, $text.Trim() + "`n", (New-Object System.Text.UTF8Encoding($false)))

function Wait-Quiet {
    $t0 = Get-Date
    while ($true) {
        $busy = (1..5 | ForEach-Object { (Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average; Start-Sleep 2 }) |
            Measure-Object -Average | Select-Object -ExpandProperty Average
        $other = Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.Name -match '^(ail|ail-llm|llama-bench|llama-cli|cargo|clang)$' }
        if ($busy -lt 10 -and -not $other) { return }
        if (((Get-Date) - $t0).TotalMinutes -gt 120) { Say ("still busy ({0:N0}%), going on anyway" -f $busy); return }
        Say ("waiting for a quiet machine ({0:N0}% busy)" -f $busy); Start-Sleep 60
    }
}

function Ours([string]$Exe, [string]$model, [int]$t, $envs, [int]$n = 1, [string]$extra = '') {
    $err = Join-Path $Work 'o.err'; $out = Join-Path $Work 'o.out'
    $all = @{ 'AIL_THREADS' = "$t"; 'AIL_LLM_IGNORE_EOS' = '1'; 'AIL_POOL_PIN' = $null; 'AIL_LLM_TIME_PROMPT' = $null }
    foreach ($k in $envs.Keys) { $all[$k] = $envs[$k] }
    $saved = @{}
    foreach ($k in $all.Keys) { $saved[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $all[$k]) }
    try {
        $p = Start-Process -FilePath $Exe -ArgumentList "`"$model`" --prompt-file `"$pf`" -n $n --act 8 --no-lookup $extra" -NoNewWindow -PassThru -RedirectStandardError $err -RedirectStandardOutput $out
        $h = $p.Handle
        $p.WaitForExit()
    } finally {
        foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
    }
    $e = Get-Content $err -Raw
    Add-Content $log "t$t $(($envs.GetEnumerator() | ForEach-Object { "$($_.Name)=$($_.Value)" }) -join ' ')"; Add-Content $log $e
    $r = [pscustomobject]@{ pp = 0.0; n = 0; err = $e }
    if ($e -match 'prompt (\d+) tok in \d+ ms \(([0-9.]+) tok/s\)') { $r.n = [int]$Matches[1]; $r.pp = [double]$Matches[2] }
    $r
}
function Llama([string]$model, [int]$t, [int]$n, [string[]]$more = @()) {
    if (-not $LlamaBench) { return 0.0 }
    $ErrorActionPreference = 'Continue'
    $o = & $LlamaBench -m $model -p $n -n 0 -t $t -r 1 -o csv @more 2>$null
    $ErrorActionPreference = 'Stop'
    Add-Content $log "llama t$t"; Add-Content $log ($o -join "`n")
    $rows = $o | ConvertFrom-Csv
    if ($rows) { [double](@($rows)[-1].avg_ts) } else { 0.0 }
}
function Med($xs) { $s = @($xs | Sort-Object); if ($s.Count -eq 0) { return 0.0 }; if ($s.Count % 2) { $s[[int][math]::Floor($s.Count / 2)] } else { ($s[$s.Count / 2 - 1] + $s[$s.Count / 2]) / 2 } }
function Mx($xs) { ($xs | Measure-Object -Maximum).Maximum }

$cpuName = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name
Put "# F16 / BF16 prompts on native Windows, $env:COMPUTERNAME, $stamp"
Put ''
Put "$cpuName. Ail-LLM $Branch $sha on AIL $($AilCommit.Substring(0,9)), ``--act 8 --no-lookup``, ~450-token prompt, $Reps interleaved runs a variant and thread count. main = $Main, new = the branch, both = the branch with HALF32_CHUNK_COLS 16384 on the pin with the F16 kernel of AIL $Kernel, kern = main with that kernel, llama = llama-bench -p N on the CPU, llama0 = the same with --repack 0. Log: ``$log``."
function V($h) { $o = @{ 'AIL_LLM_TIME_PROMPT' = '1' }; foreach ($k in $h.Keys) { $o[$k] = $h[$k] }; $o }
$vars = [ordered]@{
    'main'   = (V @{})
    'new'    = (V @{})
    'both'   = (V @{})
    'kern'   = (V @{})
    'llama'  = $null
    'llama0' = $null
}
foreach ($model in $Models) {
    $name = Split-Path -Leaf $model
    Put ''
    Put "## $name"
    Put ''
    Put '| threads | variant | tok/s best/med | vs main (med) | stage line (median run) |'
    Put '|---|---|---|---|---|'
    $warm = Ours $ExeMain $model 8 @{}
    $null = Ours $ExeNew $model 8 @{}
    $null = Ours $ExeBoth $model 8 @{}
    $null = Ours $ExeKern $model 8 @{}
    foreach ($t in $Threads) {
        Wait-Quiet
        $res = @{}
        foreach ($v in $vars.Keys) { $res[$v] = @() }
        for ($i = 0; $i -lt $Reps; $i++) {
            foreach ($v in $vars.Keys) {
                if ($v -like 'llama*') {
                    $more = if ($v -eq 'llama0') { @('--repack', '0') } else { @() }
                    $res[$v] += [pscustomobject]@{ pp = (Llama $model $t $warm.n $more); line = '' }
                    continue
                }
                $ex = if ($v -eq 'main') { $ExeMain } elseif ($v -eq 'new') { $ExeNew } elseif ($v -eq 'kern') { $ExeKern } else { $ExeBoth }
                $r = Ours $ex $model $t $vars[$v]
                $line = ($r.err -split "`r?`n" | Where-Object { $_ -match '^(passes|prompt blocks)' } | Select-Object -First 1)
                $res[$v] += [pscustomobject]@{ pp = $r.pp; line = $line }
            }
        }
        $bm = Med ($res['main'] | ForEach-Object { $_.pp })
        foreach ($v in $vars.Keys) {
            if ($res[$v].Count -eq 0) { continue }
            $pps = @($res[$v] | ForEach-Object { $_.pp })
            $sorted = @($res[$v] | Sort-Object pp)
            $mid = $sorted[[int][math]::Floor($sorted.Count / 2)]
            $m = Med $pps
            $ratio = if ($bm -gt 0) { '{0:N3}' -f ($m / $bm) } else { '-' }
            $short = ($mid.line -replace '^passes: ', '' -replace '; experts 0', '')
            Put ("| {0} | {1} | {2:N1}/{3:N1} | {4} | {5} |" -f $t, $v, (Mx $pps), $m, $ratio, $short)
        }
    }
}
Say "done: $md"
