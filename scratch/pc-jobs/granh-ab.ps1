# PC A/B for Ail-LLM PR 590 (longctx-cpu): the prompt MLP's tasks split over token runs. One build of the PR's branch;
# AIL_LLM_FFN_RUNS=1 is the old behaviour. Prompt tok/s at 8 and 12 threads, old vs new vs llama-bench, interleaved,
# median of -Reps, and the logits of old and new compared. Writes E:\AIL\granh\ab-STAMP.md. About 15 minutes.
#   powershell -NoProfile -ExecutionPolicy Bypass -File ab.ps1
param(
    [string]$Commit = 'e06a723',
    [string]$Work = 'E:\AIL\g4wide',
    [string]$LlamaBench = 'E:\AIL\Ail-LLM\build\bench-deps\llama-cpu\llama-bench.exe',
    [int]$Reps = 5
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
New-Item -ItemType Directory -Force $Work, 'E:\AIL\granh' | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd-HHmm'
$md = "E:\AIL\granh\ab-$stamp.md"
$log = "E:\AIL\granh\ab-$stamp.log"
function Say([string]$s) { Write-Host "[ab] $s"; Add-Content $log "# $s" }
function Put([string]$s) { Add-Content $md $s; Write-Host $s }
if (-not (Test-Path $LlamaBench)) { throw "no $LlamaBench (-LlamaBench)" }

# --- Build. git writes progress to stderr: run it with Stop off.
$ErrorActionPreference = 'Continue'
$src = Join-Path $Work 'Ail-LLM'
if (-not (Test-Path (Join-Path $src '.git'))) { git clone -q https://github.com/kksimp/Ail-LLM $src 2>&1 | Out-Null }
Set-Location $src
git fetch -q origin 2>&1 | Out-Null
git checkout -q -f --detach $Commit 2>&1 | Out-Null
$rev = (git rev-parse --short HEAD)
Remove-Item -Force -ErrorAction SilentlyContinue build\ail-llm.exe
& powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 build *> (Join-Path $Work "build-$stamp.log")
$ErrorActionPreference = 'Stop'
$Exe = Join-Path $src 'build\ail-llm.exe'
if (-not (Test-Path $Exe)) { Get-Content (Join-Path $Work "build-$stamp.log") -Tail 30; throw 'build failed' }

$promptText = @'
The harbour town woke slowly that autumn. Fishing boats came in before dawn, their decks stacked with crates of mackerel and herring, and the gulls followed them past the breakwater in a loud white cloud. On the quay, the auction house opened its shutters at six, and buyers from the inland markets argued over prices while the ice machines hummed behind them. By eight the cafes were full of people reading the morning papers, which that week were mostly about the new railway line, the price of diesel and a dispute between the council and the ferry company over the timetable for the winter months.
Further up the hill, the old school had been turned into a library and a small museum. Its collection was modest: a few ship models, a wall of photographs from the great storm of the last century, the logbooks of the lifeboat station and a cabinet of instruments that nobody could quite identify. Volunteers ran it on weekdays, and the most popular exhibit was a map of the coast drawn by a lighthouse keeper who had spent forty years measuring the tides and recording every wreck he saw.
In the evenings the town changed again. Lights came on along the promenade, the fish restaurants set out their tables, and a brass band practised in the hall behind the church. Visitors walked out to the end of the pier to watch the sun go down over the islands, and the locals complained, as they always did, that the summer people had stayed too long. Yet everyone agreed that the season had been a good one, better than the year before, and that the town would need every bit of that money once the gales arrived and the roads to the north were closed by snow.
The council met on Thursday to discuss the harbour wall. Engineers had found cracks in the older section, and repairs would take most of the winter. Some members wanted to raise the harbour dues to pay for it; others argued that the boats could not afford another increase after a difficult year. The meeting ran late, and in the end they agreed only to ask for more estimates and to meet again in a month.
'@
$promptFile = Join-Path $Work 'granh-prompt.txt'
[IO.File]::WriteAllText($promptFile, $promptText.Trim() + "`n", (New-Object System.Text.UTF8Encoding($false)))

function Wait-Quiet {
    $t0 = Get-Date
    while ($true) {
        # CIM, not Get-Counter: on the PC Get-Counter fails ("negative denominator").
        $busy = (1..10 | ForEach-Object { (Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average; Start-Sleep 2 }) |
            Measure-Object -Average | Select-Object -ExpandProperty Average
        $gate = Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.Name -match '^(ail|ail-llm|llama-bench|llama-cli|cargo|clang)$' }
        if ($busy -lt 10 -and -not $gate) { return }
        if (((Get-Date) - $t0).TotalMinutes -gt 120) { Say ("still busy ({0:N0}%), going on anyway" -f $busy); return }
        Say ("waiting for a quiet machine ({0:N0}% busy)" -f $busy); Start-Sleep 60
    }
}

# One ail-llm run with the settings $envs; returns tok/s and the whole standard error.
function Ours([int]$thr, [int]$n, $envs, [string]$extra = '') {
    $err = Join-Path $Work 'gh.err'; $out = Join-Path $Work 'gh.out'
    $all = @{ 'AIL_THREADS' = "$thr"; 'AIL_LLM_IGNORE_EOS' = '1' }
    foreach ($k in $envs.Keys) { $all[$k] = $envs[$k] }
    $saved = @{}
    foreach ($k in $all.Keys) { $saved[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $all[$k]) }
    try {
        $p = Start-Process -FilePath $Exe -ArgumentList "`"$Model`" --prompt-file `"$promptFile`" -n $n --act 8 --no-lookup $extra" -NoNewWindow -PassThru -RedirectStandardError $err -RedirectStandardOutput $out
        $h = $p.Handle
        $p.WaitForExit()
    } finally {
        foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
    }
    $e = Get-Content $err -Raw
    $r = [pscustomobject]@{ pp = 0.0; tg = 0.0; err = $e; rc = $p.ExitCode }
    if ($e -match 'prompt (\d+) tok in \d+ ms \(([0-9.]+) tok/s\)') { $r.pp = [double]$Matches[2] }
    if ($e -match 'generated \d+ tok in \d+ ms \(([0-9.]+) tok/s\)') { $r.tg = [double]$Matches[1] }
    if ($p.ExitCode -ne 0) { Say "ail-llm exit $($p.ExitCode) (t$thr n$n)" }
    $r
}
function LlamaRun([int]$thr, [string]$testArgs) {
    $out = Join-Path $Work 'gh-lb.out'; $err = Join-Path $Work 'gh-lb.err'
    $p = Start-Process -FilePath $LlamaBench -ArgumentList "-m `"$Model`" -t $thr -r 1 -o csv $testArgs" -NoNewWindow -PassThru -RedirectStandardError $err -RedirectStandardOutput $out
    $h = $p.Handle
    $p.WaitForExit()
    try { $rows = @(Get-Content $out -Raw | ConvertFrom-Csv); return [double]$rows[-1].avg_ts } catch { return 0.0 }
}
function Med($xs) { $s = @($xs | Where-Object { $_ -gt 0 } | Sort-Object); if ($s.Count -eq 0) { return 0.0 }; if ($s.Count % 2) { $s[[int][math]::Floor($s.Count / 2)] } else { ($s[$s.Count / 2 - 1] + $s[$s.Count / 2]) / 2 } }

$found = @(Get-ChildItem -Recurse 'E:\AIL\models' -Filter '*.gguf' -ErrorAction SilentlyContinue)
$want = [ordered]@{
    'granite-h-350m' = '*granite-4.0-h-350m*q4_k_m*.gguf'
    'llama32-1b' = '*llama-3.2-1b*q4_k_m*.gguf'
    'smollm2-1.7b' = '*smollm2-1.7b*q4_k_m*.gguf'
    'lfm2-1.2b' = '*lfm2-1.2b*q4_k_m*.gguf'
}
$cpuName = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name
Put "# PR 590 A/B, prompt MLP tasks over runs, native Windows, $env:COMPUTERNAME, $stamp"
Put ''
Put "$cpuName. ail-llm $rev, ``--act 8 --no-lookup``, the ~425-token prompt, 8 decode tokens. old = AIL_LLM_FFN_RUNS=1. Median of $Reps, interleaved."
Put ''
Put '| model | threads | logits | old | new | new/old | llama |'
Put '|---|---|---|---|---|---|---|'
foreach ($name in $want.Keys) {
    $Model = $found | Where-Object { $_.Name -like $want[$name] } | Select-Object -First 1 -ExpandProperty FullName
    if (-not $Model) { Put "| $name | - | missing | | | | |"; continue }
    Wait-Quiet
    $null = Ours 8 1 @{}
    foreach ($thr in @(8, 12)) {
        $h = @{}
        foreach ($k in @('old', 'new')) {
            $f = Join-Path $Work "gh-$k.bin"
            $envs = if ($k -eq 'old') { @{ 'AIL_LLM_FFN_RUNS' = '1' } } else { @{} }
            $null = Ours $thr 8 $envs "--logits `"$f`""
            $h[$k] = (Get-FileHash -Algorithm SHA256 $f).Hash
        }
        $same = if ($h['old'] -eq $h['new']) { 'same' } else { 'DIFFER' }
        $old = @(); $new = @(); $lp = @()
        for ($i = 0; $i -lt $Reps; $i++) {
            $old += (Ours $thr 8 @{ 'AIL_LLM_FFN_RUNS' = '1' }).pp
            $new += (Ours $thr 8 @{}).pp
            $lp += (LlamaRun $thr '-p 425 -n 0')
        }
        $o = Med $old; $n = Med $new
        Put ('| {0} | {1} | {2} | {3:N0} | {4:N0} | {5:N3} | {6:N0} |' -f $name, $thr, $same, $o, $n, $(if ($o) { $n / $o } else { 0 }), (Med $lp))
    }
}
Put ''
Put "Saved: $md"
