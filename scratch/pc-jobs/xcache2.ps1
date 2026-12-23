# PC job (prefix-state, 2026-12-22): Ail-LLM draft PR 452 (--gpu-moe cache:MIB, a mixture's most-used experts on the RTX 3070)
# again, now that AIL has the CUDA launch fix (kksimp/ail#2881, in main's own AIL pin). On 2026-12-20 it was exact but 13 times
# slower than the CPU, because of that. One build: the PR's head, which has main merged in, on AIL -Ail.
# Checks that the logits equal the CPU's, then times CPU, cache and OLMoE whole on the card, median of -Reps in turn.
# Native Windows, everything under E:\AIL, models already there. No installs, no downloads but git. About 30 minutes.
#   powershell -NoProfile -ExecutionPolicy Bypass -File xcache.ps1
# Writes E:\AIL\xcache\xcache-STAMP.md (and prints it).
param(
    [string]$Commit = '73ba6255aa2a6bad4d2add79ae96180c141574ec',
    [string]$Ail = '8a8aa55c58197f36536c136cd487a5d1b94ab907',
    [string]$Work = 'E:\AIL\xcache',
    [int]$Reps = 3,
    [int]$N = 64
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
New-Item -ItemType Directory -Force $Work | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd-HHmm'
$md = Join-Path $Work "xcache-$stamp.md"
$log = Join-Path $Work "xcache-$stamp.log"
function Say([string]$s) { Write-Host "[xcache] $s"; Add-Content $log "# $s" }
function Put([string]$s) { Add-Content $md $s; Write-Host $s }

# Build cache and temporary files stay off C:.
$env:AIL_CACHE_DIR = 'E:\AIL\ail-cache'
$env:TEMP = 'E:\AIL\tmp'; $env:TMP = 'E:\AIL\tmp'
New-Item -ItemType Directory -Force $env:AIL_CACHE_DIR, $env:TEMP | Out-Null

# --- Builds. git writes progress to stderr: run it with Stop off.
$ErrorActionPreference = 'Continue'
$src = Join-Path $Work 'Ail-LLM'
if (-not (Test-Path (Join-Path $src '.git'))) { git clone -q https://github.com/kksimp/Ail-LLM $src 2>&1 | Out-Null }
Set-Location $src
git fetch -q origin 2>&1 | Out-Null
git fetch -q origin pull/452/head 2>&1 | Out-Null
git checkout -q -f --detach $Commit 2>&1 | Out-Null
if ((git rev-parse HEAD) -ne $Commit) { throw "no commit $Commit" }
[IO.File]::WriteAllText((Join-Path $src '.ail-version'), "$Ail`n")
function Build([string]$name) {
    Remove-Item -Force -ErrorAction SilentlyContinue build\ail-llm.exe
    $bl = Join-Path $Work "build-$name-$stamp.log"
    # Up to 3 tries: the Windows seed sometimes stops with "v385 is defined twice" (kksimp/ail#2884).
    foreach ($try in 1..3) {
        & powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 build *> $bl
        if (Test-Path 'build\ail-llm.exe') { break }
        Say "build $name, try $try failed"
    }
    if (-not (Test-Path 'build\ail-llm.exe')) { Get-Content $bl -Tail 30; throw "build $name failed" }
    Copy-Item -Force 'build\ail-llm.exe' (Join-Path $Work "ail-llm-$name.exe")
}
Build 'xcache'
$ErrorActionPreference = 'Stop'

$enc = New-Object System.Text.UTF8Encoding($false)
$promptText = @'
The harbour town woke slowly that autumn. Fishing boats came in before dawn, their decks stacked with crates of mackerel and herring, and the gulls followed them past the breakwater in a loud white cloud. On the quay, the auction house opened its shutters at six, and buyers from the inland markets argued over prices while the ice machines hummed behind them. By eight the cafes were full of people reading the morning papers, which that week were mostly about the new railway line, the price of diesel and a dispute between the council and the ferry company over the timetable for the winter months.
Further up the hill, the old school had been turned into a library and a small museum. Its collection was modest: a few ship models, a wall of photographs from the great storm of the last century, the logbooks of the lifeboat station and a cabinet of instruments that nobody could quite identify. Volunteers ran it on weekdays, and the most popular exhibit was a map of the coast drawn by a lighthouse keeper who had spent forty years measuring the tides and recording every wreck he saw.
In the evenings the town changed again. Lights came on along the promenade, the fish restaurants set out their tables, and a brass band practised in the hall behind the church. Visitors walked out to the end of the pier to watch the sun go down over the islands, and the locals complained, as they always did, that the summer people had stayed too long. Yet everyone agreed that the season had been a good one, better than the year before, and that the town would need every bit of that money once the gales arrived and the roads to the north were closed by snow.
The council met on Thursday to discuss the harbour wall. Engineers had found cracks in the older section, and repairs would take most of the winter. Some members wanted to raise the harbour dues to pay for it; others argued that the boats could not afford another increase after a difficult year. The meeting ran late, and in the end they agreed only to ask for more estimates and to meet again in a month.
'@
# About 123 tokens: the first paragraph.
$promptFile = Join-Path $Work 'p123.txt'
[IO.File]::WriteAllText($promptFile, ($promptText.Trim() -split "`r?`n")[0] + "`n", $enc)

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

# One run: prompt and decode tok/s, the ids line, the cache's own report.
function One([string]$model, [int]$n, [string]$extra, $envs) {
    $err = Join-Path $Work 'o.err'; $out = Join-Path $Work 'o.out'
    $all = @{ 'AIL_THREADS' = '12'; 'AIL_LLM_IGNORE_EOS' = '1'; 'AIL_GPU' = 'cuda'; 'AIL_LLM_XCACHE_LOG' = '64' }
    foreach ($k in $envs.Keys) { $all[$k] = $envs[$k] }
    $saved = @{}
    foreach ($k in $all.Keys) { $saved[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $all[$k]) }
    try {
        $p = Start-Process -FilePath (Join-Path $Work 'ail-llm-xcache.exe') -ArgumentList "`"$model`" --prompt-file `"$promptFile`" -n $n --no-lookup $extra" -NoNewWindow -PassThru -RedirectStandardError $err -RedirectStandardOutput $out
        $h = $p.Handle
        $p.WaitForExit()
    } finally {
        foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
    }
    $e = "$(Get-Content $err -Raw)`n$(Get-Content $out -Raw)"
    Add-Content $log "$model $extra"; Add-Content $log $e
    $r = [pscustomobject]@{ pp = 0.0; tg = 0.0; ids = ''; note = ''; cpu = $false }
    if ($e -match 'prompt \d+ tok in \d+ ms \(([0-9.]+) tok/s\)') { $r.pp = [double]$Matches[1] }
    if ($e -match 'generated \d+ tok in \d+ ms \(([0-9.]+) tok/s\)') { $r.tg = [double]$Matches[1] }
    if ($e -match '(?m)^ids (.*)$') { $r.ids = $Matches[1].Trim() }
    $r.note = (@($e -split "`r?`n" | Where-Object { $_ -match '--gpu-moe (cache: |time )' }) | Select-Object -Last 2) -join '; '
    if ($e -match 'experts stay on the CPU') { $r.cpu = $true; Say "experts stayed on the CPU: $extra" }
    if ($p.ExitCode -ne 0) { Say "exit $($p.ExitCode): $extra" }
    $r
}
function Med($xs) { $s = @($xs | Where-Object { $_ -gt 0 } | Sort-Object); if ($s.Count -eq 0) { return 0.0 }; if ($s.Count % 2) { $s[[int][math]::Floor($s.Count / 2)] } else { ($s[$s.Count / 2 - 1] + $s[$s.Count / 2]) / 2 } }

$found = @(Get-ChildItem -Recurse 'E:\AIL\models' -Filter '*.gguf' -ErrorAction SilentlyContinue)
function Find([string]$like) { $found | Where-Object { $_.Name -like $like } | Select-Object -First 1 -ExpandProperty FullName }
$big = Find '*qwen3-30b-a3b*q4_k_m*.gguf'
$small = Find '*olmoe-1b-7b*q4_k_m*.gguf'
Put "# --gpu-moe cache (Ail-LLM draft PR 452) on the RTX 3070, native Windows, $stamp"
Put ''
Put "Ail-LLM PR 452 $($Commit.Substring(0, 8)), AIL $($Ail.Substring(0, 8)), 12 threads, $N tokens, median of $Reps in turn. llama.cpp b12973 on 2026-12-20, Qwen3-30B: 36.2 tok/s with --n-cpu-moe 32, 17.9 on the CPU."
Put ''
foreach ($m in @($small, $big)) {
    if (-not $m) { continue }
    $ref = Join-Path $Work 'ref.bin'; $x = Join-Path $Work 'x.bin'
    Remove-Item -Force -ErrorAction SilentlyContinue $ref, $x
    [void](One $m 6 "--logits `"$ref`"" @{})
    $c = One $m 6 "--gpu-moe cache:2000 --logits `"$x`"" @{}
    $eq = (Test-Path $ref) -and (Test-Path $x) -and ((Get-FileHash $ref).Hash -eq (Get-FileHash $x).Hash)
    Put "- $(Split-Path -Leaf $m), exact mode: cache:2000 logits equal the CPU's: $(if ($eq) { 'yes' } else { 'NO' })$(if ($c.cpu) { ', but the experts stayed on the CPU' })"
}
Put ''
Put '| model | mode (--act 8) | prompt | decode | experts on the card | ids |'
Put '|---|---|---|---|---|---|'
$notes = @()
$sets = @(
    @{ m = $small; name = 'OLMoE Q4_K_M'; modes = @(@('CPU', '', @{}), @('whole on the card', '--gpu-moe exact', @{}), @('cache:2000', '--gpu-moe cache:2000', @{}), @('cache:2000, no wait', '--gpu-moe cache:2000', @{ 'AIL_LLM_XCACHE_SUBMIT' = '1' })) },
    @{ m = $big; name = 'Qwen3-30B-A3B Q4_K_M'; modes = @(@('CPU', '', @{}), @('cache:5500', '--gpu-moe cache:5500', @{}), @('cache:5500, no moves', '--gpu-moe cache:5500', @{ 'AIL_LLM_XCACHE_UP' = '0' }), @('cache:5500, no wait', '--gpu-moe cache:5500', @{ 'AIL_LLM_XCACHE_SUBMIT' = '1' })) }
)
foreach ($s in $sets) {
    if (-not $s.m) { Put "| $($s.name) | no model file | | | | |"; continue }
    Wait-Quiet
    [void](One $s.m 4 '--act 8' @{})
    $k = $s.modes.Count
    $pp = @{}; $tg = @{}; $id = @{}; $oc = @{}
    for ($i = 0; $i -lt $k; $i++) { $pp[$i] = @(); $tg[$i] = @(); $id[$i] = ''; $oc[$i] = $false }
    for ($r = 0; $r -lt $Reps; $r++) {
        for ($i = 0; $i -lt $k; $i++) {
            $a = One $s.m $N "--act 8 $($s.modes[$i][1])" $s.modes[$i][2]
            $pp[$i] += $a.pp; $tg[$i] += $a.tg; $id[$i] = $a.ids; if ($a.cpu) { $oc[$i] = $true }
            if ($r -eq 0 -and $a.note) { $notes += "- $($s.name), $($s.modes[$i][0]): $($a.note)" }
        }
    }
    for ($i = 0; $i -lt $k; $i++) {
        Put ('| {0} | {1} | {2:N0} | {3:N1} | {4} | {5} |' -f $s.name, $s.modes[$i][0], (Med $pp[$i]), (Med $tg[$i]), $(if (-not $s.modes[$i][1]) { '-' } elseif ($oc[$i]) { 'NO, stayed on the CPU' } else { 'yes' }), $(if ($i -eq 0) { 'the CPU''s fold' } elseif ($id[$i] -and $id[$i] -eq $id[1]) { 'same as the other card rows' } else { 'DIFFER from the first card row' }))
    }
}
Put ''
foreach ($n2 in $notes) { Put $n2 }
Put ''
Put "Saved: $md"
