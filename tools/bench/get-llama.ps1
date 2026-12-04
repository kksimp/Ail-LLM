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

# llama.cpp's build releases (bNNNNN) are marked prerelease, so releases/latest can name a tag with no binaries:
# take the newest release that has a Windows CPU build, or $env:LLAMA_TAG.
$hdr = @{ 'User-Agent' = 'ail-llm-bench' }
if ($env:LLAMA_TAG) {
    $rel = Invoke-RestMethod -Headers $hdr -Uri "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/$($env:LLAMA_TAG)"
} else {
    # Windows PowerShell 5.1 hands a JSON array down a pipeline as one object: keep it in a variable first.
    $all = Invoke-RestMethod -Headers $hdr -Uri 'https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=30'
    $rel = $all | Where-Object { $_.assets | Where-Object { $_.name -match '-bin-win-cpu-x64\.zip$' } } | Select-Object -First 1
}
if (-not $rel) { Write-Error 'no llama.cpp release with Windows builds found (set $env:LLAMA_TAG)'; exit 1 }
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

if (-not (Get-Asset '^llama-.*-bin-win-cpu-x64\.zip$' "$dir\llama-cpu")) { Write-Error "release $tag has no Windows CPU build"; exit 1 }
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
# llama.cpp's Windows builds need the Visual C++ runtime (ail-llm does not).
if (-not (Test-Path "$env:SystemRoot\System32\vcruntime140_1.dll")) {
    Write-Host 'note: the Visual C++ 2015-2022 runtime is missing, so llama.cpp will not start (exit 0xC0000135).'
    Write-Host '      Install it with: winget install Microsoft.VCRedist.2015+.x64'
}
Write-Host "ready in $dir"
