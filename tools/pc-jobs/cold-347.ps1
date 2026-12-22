# Cold and warm first prompts of Ail-LLM PR 599 on Windows: the file read ahead (default) against not (AIL_LLM_AHEAD=0).
#   powershell -ExecutionPolicy Bypass -File cold-347.ps1 -Exe ail-llm-ahead.exe -Models a.gguf,b.gguf [-Reps 3] [-Llama llama-completion.exe]
# "cold": Windows drops a file's cached pages when it is opened without buffering and nobody else has it open. No admin
# rights, nothing installed, nothing deleted; output and logs go to -Out.
param([string]$Exe, [string[]]$Models, [int]$Reps = 3, [string]$Llama = "", [string]$Out = "cold-347-out")
$ErrorActionPreference = "Stop"
if ($Models.Count -eq 1) { $Models = $Models[0].Split(",") }
New-Item -ItemType Directory -Force $Out | Out-Null
$Out = (Resolve-Path $Out).Path
$prompt = ((1..16 | ForEach-Object { "The river $_ runs past the old mill and the $($_ * 7) boats that wait there for rain." }) -join " ")
function Drop-Cache($f) {
  $s = New-Object System.IO.FileStream($f, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite, 4096, [System.IO.FileOptions]0x20000000)
  $s.Dispose()
}
function Med($a) { $b = @($a | Sort-Object); $b[[int][math]::Floor(($b.Count - 1) / 2)] }
function Run-One($bin, $argline, $ahead) {
  $env:AIL_LLM_AHEAD = $ahead
  $env:AIL_LLM_AHEAD_LOG = "1"
  $o = Join-Path $Out "o.txt"; $e = Join-Path $Out "e.txt"
  $w = [System.Diagnostics.Stopwatch]::StartNew()
  $p = Start-Process -FilePath $bin -ArgumentList $argline -NoNewWindow -PassThru -RedirectStandardOutput $o -RedirectStandardError $e
  $null = $p.Handle
  $peak = 0
  while (-not $p.WaitForExit(50)) { try { $p.Refresh(); if ($p.PeakWorkingSet64 -gt $peak) { $peak = $p.PeakWorkingSet64 } } catch { } }
  $ms = $w.ElapsedMilliseconds
  $err = [System.IO.File]::ReadAllText($e)
  if ($p.ExitCode -ne 0) { throw "exit $($p.ExitCode): $err" }
  $r = @{ whole = $ms; peak = [int]($peak / 1MB); load = -1; prompt = -1; first = -1; ahead = "-"; out = (Get-FileHash $o -Algorithm MD5).Hash.Substring(0, 6) }
  if ($err -match "load (\d+) ms \| prompt \d+ tok in (\d+) ms.*?first token at (\d+) ms") { $r.load = [int]$Matches[1]; $r.prompt = [int]$Matches[2]; $r.first = [int]$Matches[3] }
  if ($err -match "read ahead: (.*)") { $r.ahead = $Matches[1].Trim() }
  $r
}
$Exe = (Resolve-Path $Exe).Path
"exe " + (Get-FileHash $Exe -Algorithm SHA256).Hash.ToLower()
foreach ($m in $Models) {
  $f = (Resolve-Path $m).Path
  "== $(Split-Path $f -Leaf) $([int]((Get-Item $f).Length / 1MB)) MB"
  $kinds = @("off", "on"); if ($Llama -ne "") { $kinds += "llama" }
  $all = @{}
  for ($i = 0; $i -lt $Reps; $i++) {
    foreach ($temp in @("cold", "warm")) {
      $order = @($kinds); if ($i % 2 -eq 1) { [array]::Reverse($order) }
      foreach ($k in $order) {
        if ($temp -eq "cold") { Drop-Cache $f }
        if ($k -eq "llama") { $r = Run-One $Llama "-m `"$f`" -p `"$prompt`" -n 8 --temp 0 -no-cnv -ngl 0" "0" }
        else { $r = Run-One $Exe "`"$f`" `"$prompt`" -n 8" $(if ($k -eq "off") { "0" } else { "" }) }
        $key = "$temp $k"; if (-not $all.ContainsKey($key)) { $all[$key] = @() }
        $all[$key] += , $r
        "  run $i $key whole $($r.whole) load $($r.load) prompt $($r.prompt) first $($r.first) peak $($r.peak) MB, ahead $($r.ahead), out $($r.out)"
      }
    }
  }
  foreach ($key in ($all.Keys | Sort-Object)) {
    $rs = $all[$key]
    "  MEDIAN $key whole $(Med ($rs | ForEach-Object { $_.whole })) load $(Med ($rs | ForEach-Object { $_.load })) prompt $(Med ($rs | ForEach-Object { $_.prompt })) first $(Med ($rs | ForEach-Object { $_.first })) peak $(Med ($rs | ForEach-Object { $_.peak })) MB"
  }
}
