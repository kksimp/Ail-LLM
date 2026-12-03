# Fetches what .\run.ps1 bench races against on Windows, into build\bench-deps (run through .\run.ps1 bench-setup):
#   llama.cpp's latest Windows release in three builds (cpu, vulkan, cuda with its runtime DLLs), each in its own folder,
#   and the public Qwen2.5-Coder-1.5B-Instruct Q4_K_M GGUF file (the file docs/BENCHMARKS.md uses on the Mac).
# Set $env:LLAMA_TAG to pin a llama.cpp release (for example b7100); the tag used is written to build\bench-deps\llama-tag.txt.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Set-Location (Split-Path (Split-Path $PSScriptRoot))
$dir = 'build\bench-deps'
New-Item -ItemType Directory -Force $dir | Out-Null
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$api = if ($env:LLAMA_TAG) { "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/$($env:LLAMA_TAG)" }
       else { 'https://api.github.com/repos/ggml-org/llama.cpp/releases/latest' }
$rel = Invoke-RestMethod -Uri $api -Headers @{ 'User-Agent' = 'ail-llm-bench' }
$tag = $rel.tag_name
Set-Content "$dir\llama-tag.txt" $tag
Write-Host "llama.cpp $tag"

function Get-Asset([string]$pattern, [string]$into) {
    $a = $rel.assets | Where-Object { $_.name -match $pattern } | Select-Object -First 1
    if (-not $a) { Write-Host "  no asset matches $pattern"; return $false }
    if (Test-Path "$into\.done-$($a.name)") { return $true }
    New-Item -ItemType Directory -Force $into | Out-Null
    $zip = "$dir\$($a.name)"
    Write-Host "  $($a.name)"
    Invoke-WebRequest -Uri $a.browser_download_url -OutFile $zip -UseBasicParsing
    Expand-Archive -Force $zip $into
    Remove-Item $zip
    New-Item -ItemType File "$into\.done-$($a.name)" | Out-Null
    return $true
}

$null = Get-Asset '^llama-.*-bin-win-cpu-x64\.zip$' "$dir\llama-cpu"
$null = Get-Asset '^llama-.*-bin-win-vulkan-x64\.zip$' "$dir\llama-vulkan"
if (Get-Asset '^llama-.*-bin-win-cuda-12\.[0-9]+-x64\.zip$' "$dir\llama-cuda") {
    $null = Get-Asset '^cudart-llama-bin-win-cuda-12\.[0-9]+-x64\.zip$' "$dir\llama-cuda"
}

$gguf = "$dir\qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"
if (-not (Test-Path $gguf)) {
    Write-Host '  qwen2.5-coder-1.5b-instruct-q4_k_m.gguf'
    Invoke-WebRequest -UseBasicParsing -OutFile "$gguf.part" `
        -Uri 'https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf'
    Move-Item "$gguf.part" $gguf
}
Write-Host "ready in $dir"
