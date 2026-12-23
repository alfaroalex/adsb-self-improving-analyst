# Run the bake-off against several models, one at a time, unattended.
#   .\scripts\bakeoff_all.ps1                     (the candidate list below)
#   .\scripts\bakeoff_all.ps1 -Repeats 1 -Models gemma-4-26B-A4B-it-Q4_0.gguf
# For each model: start llama-server on :8080 (same flags as serve.ps1), wait
# until /health answers, run `bench.bakeoff --label <model>-r<n>` Repeats times,
# then stop the server. Server output goes to runs\server_<model>.log.
# --reasoning-budget N: llama.cpp ends the model's thinking after N tokens and
# makes it answer. Without it Gemma 4 thought for all 4096 tokens and never answered.
# Leaves :8080 empty at the end: restart the analyst with serve.ps1.
param(
    [string[]]$Models = @(
        'gpt-oss-20b-MXFP4.gguf',
        'gemma-4-26B-A4B-it-Q4_0.gguf',
        'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.gguf',
        'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf',
        'Qwen3.8-27B-Q4_K_M.gguf'),
    [int]$Repeats = 3,
    [int]$ReasoningBudget = 2048    # same thinking cap for every model, so none spends its whole answer budget thinking
)
$py = "$env:USERPROFILE\.venvs\sia\Scripts\python.exe"
$exe = "$env:USERPROFILE\llama.cpp\b13591\llama-server.exe"
foreach ($m in $Models) {
    $label = ($m -replace '\.gguf$', '').ToLower()
    $log = "runs\server_$label.log"
    Write-Host "=== $m"
    $srv = Start-Process -FilePath $exe -PassThru -NoNewWindow -RedirectStandardError $log `
        -ArgumentList @('-m', "$env:USERPROFILE\models\$m", '-ngl', '999', '-c', '16384', '--port', '8080',
                        '-fa', 'on', '--metrics', '--jinja', '--parallel', '1',
                        '--reasoning-budget', $ReasoningBudget, '--reasoning-budget-message', '"Time to give the final answer."')   # Start-Process does not quote for us
    $ready = $false
    for ($i = 0; $i -lt 180 -and -not $srv.HasExited; $i++) {     # up to 6 min to load
        Start-Sleep -Seconds 2
        try { if ((Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8080/health -TimeoutSec 2).StatusCode -eq 200) { $ready = $true; break } } catch {}
    }
    if (-not $ready) { Write-Host "    server did not come up, see $log"; if (-not $srv.HasExited) { Stop-Process -Id $srv.Id -Force }; continue }
    for ($r = 1; $r -le $Repeats; $r++) {
        Write-Host "    run $r of $Repeats"
        cmd /c "$py -m bench.bakeoff --label $label-r$r > runs\bake_$label-r$r.log 2>&1"   # cmd: plain UTF-8 log, no PowerShell error wrapping
    }
    Stop-Process -Id $srv.Id -Force
    Start-Sleep -Seconds 3                                          # let the GPU memory free up
}
& $py -m bench.bakeoff --table
