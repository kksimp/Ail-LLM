# Makes ail-llm's download for Windows (the twin of app.sh), into build\release:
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

# What `ail package` has no option for (installer.py does it on Linux): the `ail-llm` command in a terminal, and taking out
# the menu entry of AIL Chat, the app's name in 0.1.0.
$top = "ail-llm-$version-windows-x64"
$file = Join-Path $PWD "build\release\$top\app\install.ps1"
$text = [IO.File]::ReadAllText($file).Replace("`r", '')
function Put([string]$before, [string]$new) {
    if (($script:text.Split([string[]]@($before), 'None').Count) -ne 2) { Fail "install.ps1 has changed: '$before'" }
    $script:text = $script:text.Replace($before, $new + $before)
}
Put "# Whether Install.cmd or Remove.cmd was double-clicked" @'
# Puts the folder of ail-llm.exe, the command line, on this user's PATH, or takes it off. The value is read as it is
# written, so what it says with %NAMES% stays so; setting a variable tells the programs that are open.
function Set-Command([bool]$on) {
    $engine = Join-Path $to 'app\files\engine'
    $key = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey('Environment')
    $was = [string]$key.GetValue('Path', '', 'DoNotExpandEnvironmentNames')
    $kept = @($was.Split(';') | Where-Object { $_ -and $_ -ne $engine })
    if ($on) { $kept += $engine }
    $key.SetValue('Path', ($kept -join ';'), 'ExpandString')
    $key.Close()
    [Environment]::SetEnvironmentVariable('AIL_LLM_INSTALL', $null, 'User')
}

'@.Replace("`r", '')
Put '    $s = (New-Object -ComObject WScript.Shell)' @'
    Set-Command $true
    $chat = Join-Path ([Environment]::GetFolderPath('Programs')) 'AIL Chat.lnk'
    if (Test-Path -LiteralPath $chat) { Remove-Item -Force -LiteralPath $chat }

'@.Replace("`r", '')
Put "    Clear-Folder `$new`n    Clear-Folder `$old`n    `"`$name is removed`"" "    Set-Command `$false`n"
[IO.File]::WriteAllText($file, $text, (New-Object Text.UTF8Encoding $true))
Copy-Item docs\INSTALL.md "build\release\$top\README.md"
Remove-Item "build\release\$top\README.txt", "build\release\$top.zip"
& "$env:SystemRoot\System32\tar.exe" -a -c -f "build\release\$top.zip" -C build\release $top
if ($LASTEXITCODE -ne 0) { Fail 'packing failed' }
