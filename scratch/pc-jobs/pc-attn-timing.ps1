# Lane whisper-enc: the device time of each GPU job in one Whisper window (CUDA, RTX 3070), with the build and files that
# pc-3070.ps1 left under E:\AIL\whisper-gpu. One run of a few seconds; builds and downloads nothing, deletes nothing.
#   powershell -NoProfile -ExecutionPolicy Bypass -File pc-attn-timing.ps1
param([string]$Work = 'E:\AIL\whisper-gpu')
$exe = Join-Path $Work 'Ail-LLM\build\ail-llm.exe'
$model = Join-Path $Work 'model'
$clip = Join-Path $Work 'audio\jfk.wav'
$vocab = Join-Path $model 'multilingual.tiktoken'
foreach ($f in $exe, $clip, $vocab, (Join-Path $model 'weights.safetensors')) { if (-not (Test-Path $f)) { Write-Host "FAIL: no $f"; exit 1 } }
$out = Join-Path $Work ('logs\attn-timing-' + (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ'))
$env:AIL_GPU = 'cuda'; $env:AIL_GPU_CU_TIMING = '2'; $env:AIL_LLM_WHISPER_PROF = '1'
$list = 'whisper', $model, $clip, '--vocab', $vocab, '--words', '--json', '--hallucination-silence', '2.0', '--language', 'en', '--no-condition', '--no-fallback', '--gpu'
$p = Start-Process -FilePath $exe -ArgumentList $list -WorkingDirectory $Work -NoNewWindow -PassThru -RedirectStandardOutput "$out.json" -RedirectStandardError "$out.err"
$null = $p.Handle
if (-not $p.WaitForExit(180000)) { $p.Kill(); Write-Host 'FAIL: stopped after 3 minutes'; exit 1 }
Write-Host "exit $($p.ExitCode); the times are in $out.err"
Get-Content "$out.err"
exit $p.ExitCode
