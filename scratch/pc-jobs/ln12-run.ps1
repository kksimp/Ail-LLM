# BLOOM 560M and GPT-2 prompt on native Windows (Ryzen 9 5900X): token-major blocks against the passes and llama.cpp, one binary.
# Run from anywhere (Windows PowerShell 5 or pwsh):
#   powershell -NoProfile -ExecutionPolicy Bypass -File run.ps1 [-Models a.gguf] [-Reps 5] [-Threads 1,8,12] [-LlamaBench path]
# Builds Ail-LLM origin/$Branch at commit $Commit in E:\AIL\ln12 against its pinned AIL (.ail-version), or -AilCommit.
# Models: the smallest bloom and gpt2 .gguf under E:\AIL\models (or -Models). llama.cpp's CPU llama-bench interleaved.
# Installs nothing. Writes E:\AIL\ln12\ln12-STAMP.md and prints it.
param(
    [string[]]$Models = @(),
    [int]$Reps = 3,
    [int[]]$Threads = @(6, 8, 10, 12),
    [string]$Branch = 'claude/arch-speed-ln12',
    [string]$Commit = '5c05e0f50f0a505cde93bc6dc038d2aaca93c96b',
    [string]$AilCommit = '',
    [string]$LlamaBench = '',
    [string]$Work = 'E:\AIL\ln12'
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
New-Item -ItemType Directory -Force $Work | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd-HHmm'
$md = Join-Path $Work "ln12-$stamp.md"
$log = Join-Path $Work "ln12-$stamp.log"
function Say([string]$s) { Write-Host "[ln12] $s"; Add-Content $log "# $s" }
function Put([string]$s) { Add-Content $md $s; Write-Host $s }

if ($Models.Count -eq 0) {
    $all = Get-ChildItem 'E:\AIL\models' -Filter '*.gguf' -ErrorAction SilentlyContinue
    $Models = @()
    foreach ($pat in @('bloom', 'gpt2|gpt-2')) {
        $g = $all | Where-Object { $_.Name -match $pat } | Sort-Object Length | Select-Object -First 1 -ExpandProperty FullName
        if ($g) { $Models += $g }
    }
    if ($Models.Count -eq 0) { throw 'no BLOOM or GPT-2 .gguf under E:\AIL\models (-Models)' }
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
git checkout -q -f --detach $Commit 2>&1 | Out-Null
$sha = (git rev-parse HEAD)
if ($sha -ne $Commit) { throw "checked out $sha, wanted $Commit" }
if (-not $AilCommit) {
    $AilCommit = (Get-Content (Join-Path $src '.ail-version') -Raw).Trim()
} elseif ($AilCommit.Length -lt 40) {
    $full = (git ls-remote https://github.com/kksimp/ail refs/heads/claude/project-thread-okipzn-w5groups) -split '\s+' | Select-Object -First 1
    if ($full -and $full.StartsWith($AilCommit)) { $AilCommit = $full }
}
[IO.File]::WriteAllText((Join-Path $src '.ail-version'), "$AilCommit`n", (New-Object System.Text.UTF8Encoding($false)))
Remove-Item -Force -ErrorAction SilentlyContinue build\ail-llm.exe
& powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 build *> (Join-Path $Work "build-$stamp.log")
$ErrorActionPreference = 'Stop'
$Exe = Join-Path $src 'build\ail-llm.exe'
if (-not (Test-Path $Exe)) { Get-Content (Join-Path $Work "build-$stamp.log") -Tail 30; throw 'build failed' }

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

function Ours([string]$model, [int]$t, $envs, [int]$n = 1, [string]$extra = '') {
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
function Llama([string]$model, [int]$t, [int]$n) {
    if (-not $LlamaBench) { return 0.0 }
    $ErrorActionPreference = 'Continue'
    $o = & $LlamaBench -m $model -p $n -n 0 -t $t -r 1 -o csv 2>$null
    $ErrorActionPreference = 'Stop'
    Add-Content $log "llama t$t"; Add-Content $log ($o -join "`n")
    $rows = $o | ConvertFrom-Csv
    if ($rows) { [double](@($rows)[-1].avg_ts) } else { 0.0 }
}
function Med($xs) { $s = @($xs | Sort-Object); if ($s.Count -eq 0) { return 0.0 }; if ($s.Count % 2) { $s[[int][math]::Floor($s.Count / 2)] } else { ($s[$s.Count / 2 - 1] + $s[$s.Count / 2]) / 2 } }
function Mx($xs) { ($xs | Measure-Object -Maximum).Maximum }

$cpuName = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name
Put "# BLOOM / GPT-2 token-major prompt blocks on native Windows, $env:COMPUTERNAME, $stamp"
Put ''
Put "$cpuName. Ail-LLM $Branch $sha on AIL $($AilCommit.Substring(0,9)), ``--act 8 --no-lookup``, ~430-token prompt, $Reps interleaved runs a variant and thread count. old = AIL_LLM_CPU_GLUE=0 (main's path), new = AIL_LLM_GLUE_MIN=512 (what the branch does by default from 8 threads), llama = llama-bench -p N on the CPU. Log: ``$log``."
function V($h) { $o = @{ 'AIL_LLM_TIME_PROMPT' = '1' }; foreach ($k in $h.Keys) { $o[$k] = $h[$k] }; $o }
$vars = [ordered]@{
    'old'   = (V @{ 'AIL_LLM_CPU_GLUE' = '0' })
    'new'   = (V @{ 'AIL_LLM_GLUE_MIN' = '512' })
    'llama' = $null
}
foreach ($model in $Models) {
    $name = Split-Path -Leaf $model
    Put ''
    Put "## $name"
    Put ''
    Put '| threads | variant | tok/s best/med | vs old (med) | stage line (median run) |'
    Put '|---|---|---|---|---|'
    $warm = Ours $model 1 @{}
    foreach ($t in $Threads) {
        Wait-Quiet
        $res = @{}
        foreach ($v in $vars.Keys) { $res[$v] = @() }
        for ($i = 0; $i -lt $Reps; $i++) {
            foreach ($v in $vars.Keys) {
                if ($v -eq 'llama') { $res[$v] += [pscustomobject]@{ pp = (Llama $model $t $warm.n); line = '' }; continue }
                $r = Ours $model $t $vars[$v]
                $line = ($r.err -split "`r?`n" | Where-Object { $_ -match '^(passes|prompt blocks)' } | Select-Object -First 1)
                $res[$v] += [pscustomobject]@{ pp = $r.pp; line = $line }
            }
        }
        $bm = Med ($res['old'] | ForEach-Object { $_.pp })
        foreach ($v in $vars.Keys) {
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
