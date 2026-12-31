# Makes the chat window an app people can install on Windows (the twin of app.sh), into build\release:
#   powershell -ExecutionPolicy Bypass -File tools\release\app.ps1 ENGINE.exe [SIGNING OPTIONS of `ail package`]
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
if ($args.Count -lt 1) { [Console]::Error.WriteLine('usage: app.ps1 ENGINE.exe'); exit 2 }
$engine = (Resolve-Path $args[0]).Path
$more = @($args | Select-Object -Skip 1)
Set-Location (Join-Path $PSScriptRoot '..\..')
function Fail([string]$m) { [Console]::Error.WriteLine("app: $m"); exit 1 }
$version = ([regex]'(?m)^VERSION := "(.*?)"').Match((Get-Content src\main.ail -Raw)).Groups[1].Value
if ((& $engine --version) -ne "ail-llm $version") { Fail "$engine is not version $version" }
$ail = $env:AIL
if (-not $ail) {
    if (-not (Test-Path .ail-src\.git)) { git clone -q https://github.com/kksimp/ail .ail-src }
    git -C .ail-src fetch -q origin
    git -C .ail-src checkout -q ((Get-Content .ail-version -Raw).Trim())
    if ($LASTEXITCODE -ne 0) { Fail 'cannot check out the pinned AIL' }
    $ail = (Resolve-Path .ail-src\ail.ps1).Path
}
$root = Split-Path -Parent $ail
$stage = 'build\app'
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force "$stage\engine", "$stage\licenses", 'build\release' | Out-Null
Copy-Item -Recurse src\chat, src\chat_main.ail $stage
Copy-Item assets\chat-icon-512.png "$stage\icon.png"
Copy-Item $engine "$stage\engine\ail-llm.exe"
Copy-Item LICENSE, THIRD-PARTY.md "$stage\licenses"
Copy-Item "$root\LICENSE" "$stage\licenses\AIL-LICENSE.txt"
Copy-Item "$root\NOTICE" "$stage\licenses\AIL-NOTICE.txt"
$pkg = (Get-Content tools\release\app.pkg -Raw).Replace('@VERSION@', $version).Replace("`r", '')
[IO.File]::WriteAllText((Join-Path $PWD "$stage\ail.pkg"), $pkg)
$env:AIL_ROOT = $root
& powershell -NoProfile -ExecutionPolicy Bypass -File $ail package build/app --out build/release @more
if ($LASTEXITCODE -ne 0) { Fail 'ail package failed' }
