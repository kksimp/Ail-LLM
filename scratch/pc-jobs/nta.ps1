# PC job (rec-decode, 2026-12-22): what the stale prefetch flag of AIL's one-token Q4_K kernel (kksimp/ail PR 3017) costs on
# the 5900X. Ail-LLM -Commit built twice on its own AIL pin: as it is (old), then with PR 3017's one line put into
# .ail-src\compiler\rt\native\rows_q4ks.ail (new; the file is put back at the end). Decode tok/s, --act 8, 1, 8 and 12
# threads, old / new / new with AIL_PF_NTA=0 (prefetcht0) / llama-bench at the same depth, interleaved, median of -Reps.
# Native Windows, everything under E:\AIL. No installs, no downloads but git. About 45 minutes, half of it the two builds.
#   powershell -NoProfile -ExecutionPolicy Bypass -File nta.ps1
# Writes E:\AIL\nta\nta-STAMP.md (and prints it).
param(
    [string]$Commit = '93f55b10',
    [string]$Work = 'E:\AIL\nta',
    [string]$LlamaBench = 'E:\AIL\Ail-LLM\build\bench-deps\llama-cpu\llama-bench.exe',
    [int]$Reps = 5,
    [int]$N = 64
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
New-Item -ItemType Directory -Force $Work | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd-HHmm'
$md = Join-Path $Work "nta-$stamp.md"
$log = Join-Path $Work "nta-$stamp.log"
function Say([string]$s) { Write-Host "[nta] $s"; Add-Content $log "# $s" }
function Put([string]$s) { Add-Content $md $s; Write-Host $s }
if (-not (Test-Path $LlamaBench)) { throw "no $LlamaBench (-LlamaBench)" }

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
git checkout -q -f --detach $Commit 2>&1 | Out-Null
$rev = (git rev-parse --short HEAD)
$pin = (Get-Content .ail-version -Raw).Trim()
$kern = 'compiler/rt/native/rows_q4ks.ail'
if (Test-Path '.ail-src\.git') { git -C .ail-src checkout -q -- $kern 2>&1 | Out-Null }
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
Build 'old'
$kf = Join-Path $src '.ail-src\compiler\rt\native\rows_q4ks.ail'
$enc = New-Object System.Text.UTF8Encoding($false)
$t = [IO.File]::ReadAllText($kf)
$nl = if ($t.Contains("`r`n")) { "`r`n" } else { "`n" }
$anchor = '    store64(blk + 64, blk + 128)' + $nl + '    if a2' + $nl
if (($t.Length - $t.Replace($anchor, '').Length) -ne $anchor.Length) { throw 'rows_q4ks.ail: the line to patch is not there once' }
$fixed = '    store64(blk + 64, blk + 128)' + $nl + '    store64(blk + 72, if pf_nta() then 1 else 0)' + $nl + '    if a2' + $nl
[IO.File]::WriteAllText($kf, $t.Replace($anchor, $fixed), $enc)
try { Build 'new' } finally { git -C .ail-src checkout -q -- $kern 2>&1 | Out-Null }
$ErrorActionPreference = 'Stop'
$hOld = (Get-FileHash -Algorithm SHA256 (Join-Path $Work 'ail-llm-old.exe')).Hash
$hNew = (Get-FileHash -Algorithm SHA256 (Join-Path $Work 'ail-llm-new.exe')).Hash
if ($hOld -eq $hNew) { throw 'the two builds are the same file: the patched AIL was not rebuilt' }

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

# One ail-llm run: decode tok/s, prompt tokens and the ids line.
function Ours([string]$which, [int]$thr, $envs) {
    $err = Join-Path $Work 'o.err'; $out = Join-Path $Work 'o.out'
    $all = @{ 'AIL_THREADS' = "$thr"; 'AIL_LLM_IGNORE_EOS' = '1' }
    foreach ($k in $envs.Keys) { $all[$k] = $envs[$k] }
    $saved = @{}
    foreach ($k in $all.Keys) { $saved[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $all[$k]) }
    try {
        $p = Start-Process -FilePath (Join-Path $Work "ail-llm-$which.exe") -ArgumentList "`"$Model`" --prompt-file `"$promptFile`" -n $N --act 8 --no-lookup --quiet" -NoNewWindow -PassThru -RedirectStandardError $err -RedirectStandardOutput $out
        $h = $p.Handle
        $p.WaitForExit()
    } finally {
        foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
    }
    $e = "$(Get-Content $err -Raw)`n$(Get-Content $out -Raw)"
    Add-Content $log "$which t$thr"; Add-Content $log $e
    $r = [pscustomobject]@{ tok = 0; tg = 0.0; ids = '' }
    if ($e -match 'prompt (\d+) tok in') { $r.tok = [int]$Matches[1] }
    if ($e -match 'generated \d+ tok in \d+ ms \(([0-9.]+) tok/s\)') { $r.tg = [double]$Matches[1] }
    if ($e -match '(?m)^ids (.*)$') { $r.ids = $Matches[1].Trim() }
    if ($p.ExitCode -ne 0) { Say "ail-llm-$which exit $($p.ExitCode) (t$thr)" }
    $r
}
function LlamaRun([int]$thr, [int]$depth) {
    $out = Join-Path $Work 'lb.out'; $err = Join-Path $Work 'lb.err'
    $p = Start-Process -FilePath $LlamaBench -ArgumentList "-m `"$Model`" -t $thr -r 1 -o csv -p 0 -n $N -d $depth" -NoNewWindow -PassThru -RedirectStandardError $err -RedirectStandardOutput $out
    $h = $p.Handle
    $p.WaitForExit()
    $o = Get-Content $out -Raw
    Add-Content $log "llama t$thr"; Add-Content $log $o
    try { $rows = @($o | ConvertFrom-Csv); return [double]$rows[-1].avg_ts } catch { return 0.0 }
}
function Med($xs) { $s = @($xs | Where-Object { $_ -gt 0 } | Sort-Object); if ($s.Count -eq 0) { return 0.0 }; if ($s.Count % 2) { $s[[int][math]::Floor($s.Count / 2)] } else { ($s[$s.Count / 2 - 1] + $s[$s.Count / 2]) / 2 } }

$found = @(Get-ChildItem -Recurse 'E:\AIL\models' -Filter '*.gguf' -ErrorAction SilentlyContinue)
$want = [ordered]@{
    'qwen2.5-1.5b' = '*qwen2.5*1.5b*q4_k_m*.gguf'
    'gemma4-e2b' = '*gemma-4-e2b*q4_k_m*.gguf'
    'olmoe-1b-7b' = '*olmoe-1b-7b*q4_k_m*.gguf'
}
$cpuName = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name
Put "# One-token Q4_K prefetch flag (AIL PR 3017), decode, native Windows, $env:COMPUTERNAME, $stamp"
Put ''
Put "$cpuName. ail-llm $rev on AIL $($pin.Substring(0, 9)), ``--act 8 --no-lookup``, ~123-token prompt, $N tokens. old = as pinned, new = with the fix, new t0 = the fix with AIL_PF_NTA=0. llama-bench -p 0 -n $N -d (the same prompt length). Tok/s, median of $Reps, interleaved."
Put ''
Put '| model | threads | ids old = new | old | new | new t0 | llama | new/old | old/llama | new/llama |'
Put '|---|---|---|---|---|---|---|---|---|---|'
foreach ($name in $want.Keys) {
    $Model = $found | Where-Object { $_.Name -like $want[$name] } | Select-Object -First 1 -ExpandProperty FullName
    if (-not $Model) { Put "| $name | - | missing | | | | | | | |"; continue }
    Say "model $Model"
    Wait-Quiet
    $depth = (Ours 'new' 8 @{}).tok
    foreach ($thr in @(1, 8, 12)) {
        $old = @(); $new = @(); $t0 = @(); $lp = @(); $same = 'same'
        for ($i = 0; $i -lt $Reps; $i++) {
            $a = Ours 'old' $thr @{}
            $b = Ours 'new' $thr @{}
            $c = Ours 'new' $thr @{ 'AIL_PF_NTA' = '0' }
            if (-not $a.ids -or $a.ids -ne $b.ids -or $a.ids -ne $c.ids) { $same = 'DIFFER' }
            $old += $a.tg; $new += $b.tg; $t0 += $c.tg
            $lp += (LlamaRun $thr $depth)
        }
        $o = Med $old; $n2 = Med $new; $z = Med $t0; $l = Med $lp
        $r1 = if ($o) { $n2 / $o } else { 0 }
        $r2 = if ($l) { $o / $l } else { 0 }
        $r3 = if ($l) { $n2 / $l } else { 0 }
        Put ('| {0} | {1} | {2} | {3:N1} | {4:N1} | {5:N1} | {6:N1} | {7:N3} | {8:N3} | {9:N3} |' -f $name, $thr, $same, $o, $n2, $z, $l, $r1, $r2, $r3)
    }
}
Put ''
Put "Saved: $md"
