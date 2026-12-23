# Where a GPT-2 and a BLOOM prompt loses time at 12 threads on native Windows (Ryzen 9 5900X): per parallel loop, the time its tasks
# are busy, how long it lasts and how long the caller works alone before it, at 2, 6 and 12 threads, and 6 threads kept on one CCD.
# Uses E:\AIL\all1223\ail-llm-new.exe where the all1223 job left it, else builds that commit in E:\AIL\ppsites. Installs nothing.
# Writes E:\AIL\ppsites\ppsites-STAMP.md and prints it.
param(
    [string[]]$Models = @(),
    [int]$Reps = 5,
    [string]$Commit = '5fe9df8ed1a0d79d1a3b0e5cdfa93a1969f3889c',
    [string]$AilCommit = '',
    [string]$LlamaBench = '',
    [string]$Work = 'E:\AIL\ppsites'
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
New-Item -ItemType Directory -Force $Work | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd-HHmm'
$md = Join-Path $Work "ppsites-$stamp.md"
$log = Join-Path $Work "ppsites-$stamp.log"
function Say([string]$s) { Write-Host "[ppsites] $s"; Add-Content $log "# $s" }
function Put([string]$s) { Add-Content $md $s; Write-Host $s }

if ($Models.Count -eq 0) {
    $all = Get-ChildItem -Recurse 'E:\AIL\models' -Filter '*.gguf' -ErrorAction SilentlyContinue
    foreach ($pat in @('bloom', 'gpt2|gpt-2')) {
        $g = $all | Where-Object { $_.Name -match $pat } | Sort-Object Length | Select-Object -First 1 -ExpandProperty FullName
        if ($g) { $Models += $g } else { Say "no model matches $pat" }
    }
    if ($Models.Count -eq 0) { throw 'none of the models under E:\AIL\models (-Models)' }
}
if (-not $LlamaBench) {
    $LlamaBench = Get-ChildItem -Recurse 'E:\AIL' -Filter 'llama-bench.exe' -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -notmatch 'cuda|vulkan' } | Select-Object -First 1 -ExpandProperty FullName
}

# --- Build. git writes progress to stderr: run it with Stop off.
$ErrorActionPreference = 'Continue'
$exes = @{ 'new' = 'E:\AIL\all1223\ail-llm-new.exe' }
if (-not (Test-Path $exes['new'])) {
$src = Join-Path $Work 'Ail-LLM'
if (-not (Test-Path (Join-Path $src '.git'))) { git clone -q https://github.com/kksimp/Ail-LLM $src 2>&1 | Out-Null }
Set-Location $src
git fetch -q origin 2>&1 | Out-Null
foreach ($b in @(, @('new', $Commit))) {
    $ErrorActionPreference = 'Continue'
    git checkout -q -f --detach $b[1] 2>&1 | Out-Null
    $sha = (git rev-parse HEAD)
    if ($sha -ne $b[1]) { throw "checked out $sha, wanted $($b[1])" }
    $AilCommit = (Get-Content (Join-Path $src '.ail-version') -Raw).Trim()
    Remove-Item -Force -ErrorAction SilentlyContinue build\ail-llm.exe
    $blog = Join-Path $Work "build-$($b[0])-$stamp.log"
    & powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 build *> $blog
    $ErrorActionPreference = 'Stop'
    $built = Join-Path $src 'build\ail-llm.exe'
    if (-not (Test-Path $built)) { Get-Content $blog -Tail 30; throw "build failed: $($b[0])" }
    $exes[$b[0]] = Join-Path $Work "ail-llm-$($b[0]).exe"
    Copy-Item -Force $built $exes[$b[0]]
}
}
$ErrorActionPreference = 'Stop'

$text = @'
The harbour town woke slowly that autumn. Fishing boats came in before dawn, their decks stacked with crates of mackerel and herring, and the gulls followed them past the breakwater in a loud white cloud. On the quay, the auction house opened its shutters at six, and buyers from the inland markets argued over prices while the ice machines hummed behind them. By eight the cafes were full of people reading the morning papers, which that week were mostly about the new railway line, the price of diesel and a dispute between the council and the ferry company over the timetable for the winter months.
Further up the hill, the old school had been turned into a library and a small museum. Its collection was modest: a few ship models, a wall of photographs from the great storm of the last century, the logbooks of the lifeboat station and a cabinet of instruments that nobody could quite identify. Volunteers ran it on weekdays, and the most popular exhibit was a map of the coast drawn by a lighthouse keeper who had spent forty years measuring the tides and recording every wreck he saw.
In the evenings the town changed again. Lights came on along the promenade, the fish restaurants set out their tables, and a brass band practised in the hall behind the church. Visitors walked out to the end of the pier to watch the sun go down over the islands, and the locals complained, as they always did, that the summer people had stayed too long. Yet everyone agreed that the season had been a good one, better than the year before, and that the town would need every bit of that money once the gales arrived and the roads to the north were closed by snow.
The council met on Thursday to discuss the harbour wall. Engineers had found cracks in the older section, and repairs would take most of the winter. Some members wanted to raise the harbour dues to pay for it; others argued that the boats could not afford another increase after a difficult year. The meeting ran late, and in the end they agreed only to ask for more estimates and to meet again in a month.
'@
$pf = Join-Path $Work 'prompt.txt'
[IO.File]::WriteAllText($pf, $text.Trim() + "`n", (New-Object System.Text.UTF8Encoding($false)))
$ps = Join-Path $Work 'short.txt'
[IO.File]::WriteAllText($ps, 'The harbour town woke slowly that autumn.', (New-Object System.Text.UTF8Encoding($false)))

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

# One run: its output, with `affinity` the logical processors it may use (0 = all).
function Go([string]$exe, [string]$argl, $envs, [long]$affinity) {
    $err = Join-Path $Work 'o.err'; $out = Join-Path $Work 'o.out'
    $saved = @{}
    foreach ($k in $envs.Keys) { $saved[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $envs[$k]) }
    try {
        $p = Start-Process -FilePath $exe -ArgumentList $argl -NoNewWindow -PassThru -RedirectStandardError $err -RedirectStandardOutput $out
        $h = $p.Handle
        if ($affinity -ne 0) { try { $p.ProcessorAffinity = [IntPtr]$affinity } catch { Say "affinity: $_" } }
        $p.WaitForExit()
    } finally {
        foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
    }
    (Get-Content $err -Raw) + "`n" + (Get-Content $out -Raw)
}
function Med($xs) { $s = @($xs | Sort-Object); if ($s.Count -eq 0) { return 0.0 }; if ($s.Count % 2) { $s[[int][math]::Floor($s.Count / 2)] } else { ($s[$s.Count / 2 - 1] + $s[$s.Count / 2]) / 2 } }
function Rat($h, $v) { $a = Med $h[$v]; $b = Med $h['main']; if ($a -gt 0 -and $b -gt 0) { '{0:N3}' -f ($a / $b) } else { '-' } }
function Mx($xs) { ($xs | Measure-Object -Maximum).Maximum }

$cpuName = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name
Put "# GPT-2 and BLOOM prompts by parallel loop, native Windows, $env:COMPUTERNAME, $stamp"
Put ''
Put "$cpuName. Ail-LLM $($Commit.Substring(0,9)), ``--act 8``, ~430-token prompt, AIL_LLM_GLUE_MIN=512, $Reps runs a row. Raw lines: ``$log``."
$one = 0xFFF   # logical processors 0-11: the first CCD's six cores
$confs = @(@('2', 2, 0), @('6', 6, 0), @('6 one CCD', 6, $one), @('12', 12, 0))
foreach ($model in $Models) {
    $name = Split-Path -Leaf $model
    Put ''
    Put "## $name"
    Put ''
    Put '| threads | held (default) tok/s med | not held tok/s med | llama tok/s med |'
    Put '|---|---|---|---|'
    $argl = "`"$model`" --prompt-file `"$pf`" -n 1 --act 8 --no-lookup"
    $null = Go $exes['new'] $argl @{ 'AIL_THREADS' = '8' } 0
    $sites = @{}
    Wait-Quiet
    foreach ($c in $confs) {
        $x = @(); $y = @(); $z = @()
        for ($i = 0; $i -lt $Reps; $i++) {
            $base = @{ 'AIL_THREADS' = "$($c[1])"; 'AIL_LLM_GLUE_MIN' = '512' }
            $o = Go $exes['new'] $argl $base $c[2]
            if ($o -match 'prompt \d+ tok in \d+ ms \(([0-9.]+) tok/s\)') { $x += [double]$Matches[1] }
            $base['AIL_LLM_HOLD'] = '0'
            $o = Go $exes['new'] $argl $base $c[2]
            if ($o -match 'prompt \d+ tok in \d+ ms \(([0-9.]+) tok/s\)') { $y += [double]$Matches[1] }
            if ($LlamaBench) {
                $o = Go $LlamaBench "-m `"$model`" -p 430 -n 0 -t $($c[1]) -r 1 -o csv" @{} $c[2]
                $rows = @(@($o -split "`r?`n" | Where-Object { $_ -match '^("|build_commit)' }) | ConvertFrom-Csv)
                if ($rows.Count) { $z += [double]$rows[-1].avg_ts }
            }
            $base['AIL_PAR_LOG'] = 'time'
            $o = Go $exes['new'] $argl $base $c[2]
            Add-Content $log "== $name | $($c[0]) | run $i"; Add-Content $log $o
            foreach ($q in [regex]::Matches($o, 'par time: site (\d+), (\d+) iterations, \d+ of \d+ workers, \d+ chunks: wall (\d+) ns, chunks (\d+) ns, caller alone before (-?\d+) ns')) {
                $key = $q.Groups[1].Value
                if (-not $sites.ContainsKey($key)) { $sites[$key] = @{} }
                if (-not $sites[$key].ContainsKey($c[0])) { $sites[$key][$c[0]] = @(0, 0.0, 0.0, 0.0) }
                $a = $sites[$key][$c[0]]
                $a[0] += 1; $a[1] += [double]$q.Groups[3].Value / 1e6; $a[2] += [double]$q.Groups[4].Value / 1e6; $a[3] += [double]$q.Groups[5].Value / 1e6
            }
        }
        Put ("| {0} | {1:N0} | {2:N0} | {3:N0} |" -f $c[0], (Med $x), (Med $y), (Med $z))
    }
    Put ''
    Put 'Milliseconds a prompt (mean of the runs): wall / tasks busy, summed over threads / caller alone before.'
    Put ''
    Put '| loop | times | 2 | 6 | 6 one CCD | 12 |'
    Put '|---|---|---|---|---|---|'
    $order = $sites.Keys | Sort-Object { if ($sites[$_].ContainsKey('12')) { -$sites[$_]['12'][1] } else { 0 } }
    foreach ($key in $order) {
        $cells = foreach ($c in $confs) {
            if ($sites[$key].ContainsKey($c[0])) { $a = $sites[$key][$c[0]]; '{0:N2} / {1:N2} / {2:N2}' -f ($a[1] / $Reps), ($a[2] / $Reps), ($a[3] / $Reps) } else { '-' }
        }
        $times = if ($sites[$key].ContainsKey('12')) { [int]($sites[$key]['12'][0] / $Reps) } else { 0 }
        Put ("| {0} | {1} | {2} |" -f $key, $times, ($cells -join ' | '))
    }
}
Say "done: $md"
