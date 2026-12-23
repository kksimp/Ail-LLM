# Text generation and prompts on native Windows (Ryzen 9 5900X), eight models: main, pull requests 656 + 659 + 661 together, and llama.cpp,
# after a ~430-token prompt and after a ~10-token one.
# Run from anywhere (Windows PowerShell 5 or pwsh): powershell -NoProfile -ExecutionPolicy Bypass -File run.ps1 [-Reps 5]
# Builds two pinned Ail-LLM commits in E:\AIL\all1223 against their pinned AIL. A model that is not on E: is skipped. Installs nothing.
# Writes E:\AIL\all1223\all1223-STAMP.md and prints it.
param(
    [string[]]$Models = @(),
    [int]$Reps = 5,
    [int[]]$Threads = @(4, 12),
    [string]$Commit = '5fe9df8ed1a0d79d1a3b0e5cdfa93a1969f3889c',
    [string]$Main = '548c68b215121ecdb8382e53723f00c561ce4a16',
    [int]$N = 96,
    [string]$AilCommit = '',
    [string]$LlamaBench = '',
    [string]$Work = 'E:\AIL\all1223'
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
New-Item -ItemType Directory -Force $Work | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd-HHmm'
$md = Join-Path $Work "all1223-$stamp.md"
$log = Join-Path $Work "all1223-$stamp.log"
function Say([string]$s) { Write-Host "[all1223] $s"; Add-Content $log "# $s" }
function Put([string]$s) { Add-Content $md $s; Write-Host $s }

if ($Models.Count -eq 0) {
    $all = Get-ChildItem -Recurse 'E:\AIL\models' -Filter '*.gguf' -ErrorAction SilentlyContinue
    foreach ($pat in @('bloom', 'gpt2|gpt-2', 'llama-3\.2-1b.*q4_k_m', 'qwen2\.5-1\.5b.*q4_k_m', 'gemma-2-2b.*q4_k_m', 'gemma-4-e2b.*q4_k_m', 'granite.*h.*q4_k_m', 'olmoe.*q4_k_m')) {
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
$src = Join-Path $Work 'Ail-LLM'
if (-not (Test-Path (Join-Path $src '.git'))) { git clone -q https://github.com/kksimp/Ail-LLM $src 2>&1 | Out-Null }
Set-Location $src
git fetch -q origin 2>&1 | Out-Null
$exes = @{}
foreach ($b in @(@('main', $Main), @('new', $Commit))) {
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

function Ours([string]$model, [int]$t, $envs, [string]$Exe, [int]$n = 1, [string]$extra = '', [string]$file = $pf) {
    $err = Join-Path $Work 'o.err'; $out = Join-Path $Work 'o.out'
    $all = @{ 'AIL_THREADS' = "$t"; 'AIL_LLM_IGNORE_EOS' = '1'; 'AIL_POOL_PIN' = $null; 'AIL_LLM_TIME_PROMPT' = $null }
    foreach ($k in $envs.Keys) { $all[$k] = $envs[$k] }
    $saved = @{}
    foreach ($k in $all.Keys) { $saved[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $all[$k]) }
    try {
        $p = Start-Process -FilePath $Exe -ArgumentList "`"$model`" --prompt-file `"$file`" -n $n --act 8 --no-lookup $extra" -NoNewWindow -PassThru -RedirectStandardError $err -RedirectStandardOutput $out
        $h = $p.Handle
        $p.WaitForExit()
    } finally {
        foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
    }
    $e = Get-Content $err -Raw
    Add-Content $log "t$t $(($envs.GetEnumerator() | ForEach-Object { "$($_.Name)=$($_.Value)" }) -join ' ')"; Add-Content $log $e
    $r = [pscustomobject]@{ pp = 0.0; pf = 0.0; n = 0; err = $e }
    if ($e -match 'generated (\d+) tok in \d+ ms \(([0-9.]+) tok/s\)') { $r.n = [int]$Matches[1]; $r.pp = [double]$Matches[2] }
    if ($e -match 'prompt \d+ tok in \d+ ms \(([0-9.]+) tok/s\)') { $r.pf = [double]$Matches[1] }
    $r
}
function Llama([string]$model, [int]$t, [int]$n, [int]$depth) {
    if (-not $LlamaBench) { return 0.0 }
    $ErrorActionPreference = 'Continue'
    $o = & $LlamaBench -m $model -p 0 -n $n -d $depth -t $t -r 1 -o csv 2>$null
    $ErrorActionPreference = 'Stop'
    Add-Content $log "llama t$t d$depth"; Add-Content $log ($o -join "`n")
    $rows = $o | ConvertFrom-Csv
    if ($rows) { [double](@($rows)[-1].avg_ts) } else { 0.0 }
}
function Med($xs) { $s = @($xs | Sort-Object); if ($s.Count -eq 0) { return 0.0 }; if ($s.Count % 2) { $s[[int][math]::Floor($s.Count / 2)] } else { ($s[$s.Count / 2 - 1] + $s[$s.Count / 2]) / 2 } }
function Rat($h, $v) { $a = Med $h[$v]; $b = Med $h['main']; if ($a -gt 0 -and $b -gt 0) { '{0:N3}' -f ($a / $b) } else { '-' } }
function Mx($xs) { ($xs | Measure-Object -Maximum).Maximum }

$cpuName = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name
$vars = [ordered]@{ 'main' = 'main'; 'new' = 'new'; 'llama' = $null }
Put "# Generation after 656 + 659 + 661, native Windows, $env:COMPUTERNAME, $stamp"
Put ''
Put "$cpuName. main = Ail-LLM $($Main.Substring(0,9)), new = $($Commit.Substring(0,9)), AIL $($AilCommit.Substring(0,9)), ``--act 8 --no-lookup``, $N tokens generated, $Reps interleaved runs. long = after a ~430-token prompt, short = after a ~10-token one. llama = llama-bench -p 0 -n $N -d 430 (long) and -d 10 (short) on the CPU. Log: ``$log``."
foreach ($model in $Models) {
    $name = Split-Path -Leaf $model
    Put ''
    Put "## $name"
    Put ''
    Put '| threads | variant | long tok/s best/med | vs main | short tok/s best/med | vs main | prompt tok/s med | vs main |'
    Put '|---|---|---|---|---|---|---|---|'
    foreach ($e in @('main', 'new')) { $null = Ours $model 8 @{} $exes[$e] 8 }
    foreach ($t in $Threads) {
        Wait-Quiet
        $long = @{}; $short = @{}; $pp = @{}
        foreach ($v in $vars.Keys) { $long[$v] = @(); $short[$v] = @(); $pp[$v] = @() }
        for ($i = 0; $i -lt $Reps; $i++) {
            foreach ($v in $vars.Keys) {
                if ($v -eq 'llama') { $long[$v] += (Llama $model $t $N 430); $short[$v] += (Llama $model $t $N 10); continue }
                $r = Ours $model $t @{} $exes[$v] $N
                $long[$v] += $r.pp; $pp[$v] += $r.pf
                $r = Ours $model $t @{} $exes[$v] $N '' $ps
                $short[$v] += $r.pp
            }
        }
        foreach ($v in $vars.Keys) {
            Put ("| {0} | {1} | {2:N1}/{3:N1} | {4} | {5:N1}/{6:N1} | {7} | {8:N0} | {9} |" -f $t, $v, (Mx $long[$v]), (Med $long[$v]), (Rat $long $v), (Mx $short[$v]), (Med $short[$v]), (Rat $short $v), (Med $pp[$v]), (Rat $pp $v))
        }
    }
}
Say "done: $md"
