# Parity scoreboard on Eva's PC: runs run.sh (next to this file) inside WSL2, where ail-llm builds
# and runs (D14). Models are found on E:\AIL\models (seen as /mnt/e/AIL/models) and in the
# folders given with -Models. The table is written to E:\AIL\logs\scoreboard\ as well.
#
#   .\run.ps1 [-Commit origin/main] [-Only "gpt2,bloom-560m"] [-Threads 12] [-Fetch] [-Models "E:\x;F:\y"]
#
# Any other knob of run.sh can be set as a WSL environment variable through -Env "NAME=VALUE NAME=VALUE".
param(
  [string]$Commit = "origin/main",
  [string]$Only = "",
  [string]$Threads = "",
  [switch]$Fetch,
  [string]$Models = "",
  [string]$Env = ""
)
$ErrorActionPreference = "Stop"

if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) { throw "WSL2 is not installed" }

function To-Wsl([string]$p) {
  $p = (Resolve-Path $p).Path
  (wsl.exe wslpath -a ($p -replace '\\', '/')).Trim()
}

$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$script = To-Wsl (Join-Path $here "run.sh")

$vars = @()
if ($Only) { $vars += "ONLY='$Only'" }
if ($Threads) { $vars += "THREADS='$Threads'" }
if ($Fetch) { $vars += "FETCH=1" }
if ($Models) {
  $dirs = ($Models -split ';' | Where-Object { $_ } | ForEach-Object { To-Wsl $_ }) -join ':'
  $vars += "MODELS='$dirs'"
}
if ($Env) { $vars += $Env }

$cmd = "$($vars -join ' ') bash '$script' '$Commit'"
Write-Host "[scoreboard] wsl: $cmd"
wsl.exe bash -lc $cmd
$code = $LASTEXITCODE

# Copy the newest table to the Windows side.
$out = "E:\AIL\logs\scoreboard"
New-Item -ItemType Directory -Force -Path $out | Out-Null
$wout = (wsl.exe wslpath -a ($out -replace '\\', '/')).Trim()
wsl.exe bash -lc "f=`$(ls -t `${WORK:-`$HOME/ail-scoreboard}/results/*.md 2>/dev/null | head -1); [ -n `"`$f`" ] && cp `"`$f`" '$wout/' && echo `"[scoreboard] copied to $out`""
exit $code
