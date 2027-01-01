# Tries the command line and the server of the Windows download, from an empty directory (the twin of smoke.sh):
#   powershell -ExecutionPolicy Bypass -File tools\release\smoke.ps1 ARCHIVE.zip MODEL.gguf [EXTRA FLAGS...]
$ErrorActionPreference = 'Stop'
if ($args.Count -lt 2) { Write-Error 'usage: smoke.ps1 ARCHIVE.zip MODEL.gguf [FLAGS...]'; exit 2 }
$archive = (Resolve-Path $args[0]).Path
$model = (Resolve-Path $args[1]).Path
$extra = @($args | Select-Object -Skip 2)
function Fail([string]$m) { [Console]::Error.WriteLine("smoke: FAIL: $m"); exit 1 }
$tmp = Join-Path ([IO.Path]::GetTempPath()) ("ail-llm-smoke-" + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory $tmp | Out-Null
$server = $null
try {
    Expand-Archive $archive $tmp
    $dir = Get-ChildItem $tmp -Directory | Select-Object -First 1
    foreach ($f in 'LICENSE', 'THIRD-PARTY.md', 'AIL-LICENSE.txt', 'AIL-NOTICE.txt') {
        if (-not (Test-Path (Join-Path $dir.FullName "app\files\licenses\$f"))) { Fail "$f is missing" }
    }
    $exe = Join-Path $dir.FullName 'app\files\engine\ail-llm.exe'
    # Windows PowerShell takes a program's standard error for an error of the script.
    $ErrorActionPreference = 'Continue'
    $v = (& $exe --version)
    if ($LASTEXITCODE -ne 0 -or -not $dir.Name.StartsWith("ail-llm-$($v -replace '^ail-llm ', '')-")) { Fail "--version says '$v' in $($dir.Name)" }
    if ((& $exe features) -notcontains 'chat-completions') { Fail 'features' }
    if (-not ((& $exe info $model) -match '"ok":true')) { Fail 'info' }
    $a = (& $exe $model 'Name three colors.' --chat -n 24 @extra 2>$null) -join "`n"
    if ($LASTEXITCODE -ne 0) { Fail 'the answer failed' }
    $b = (& $exe $model 'Name three colors.' --chat -n 24 @extra 2>$null) -join "`n"
    if (-not $a) { Fail 'no answer' }
    if ($a -cne $b) { Fail 'two greedy answers differ' }
    Write-Output $a
    $port = Get-Random -Minimum 20000 -Maximum 40000
    $q = '"' + $model + '"'
    $server = Start-Process $exe -ArgumentList (@('serve', $q, '--http', "127.0.0.1:$port") + $extra) -PassThru -WindowStyle Hidden
    $body = '{"messages":[{"role":"user","content":"Name three colors."}],"max_tokens":24}'
    $got = $null
    for ($i = 0; $i -lt 120 -and -not $got; $i++) {
        if ($server.HasExited) { Fail "the server stopped ($($server.ExitCode))" }
        try { $got = Invoke-RestMethod "http://127.0.0.1:$port/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 120 }
        catch { Start-Sleep 1 }
    }
    if (-not $got -or -not $got.choices[0].message.content) { Fail 'the server gave no answer' }
    Write-Output "smoke: ok ($v, Windows)"
} finally {
    if ($server -and -not $server.HasExited) { Stop-Process -Id $server.Id -Force }
    Start-Sleep 1
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}
