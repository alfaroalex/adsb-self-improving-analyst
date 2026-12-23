# Start a llama.cpp server for one model.
#   .\scripts\serve.ps1 -Model gpt-oss-20b-MXFP4.gguf               (analyst model, port 8080)
#   .\scripts\serve.ps1 -Model gpt-oss-20b-MXFP4.gguf -Parallel 3   (3 runs at once: eval.experiment --servers)
#   .\scripts\serve.ps1 -Model embeddinggemma-300M-Q8_0.gguf -Embedding -Port 8081
# -ngl 999      put every layer on the GPU
# -c 16384      context window (tokens); its KV cache shares the 24 GB with the weights
# -fa on        flash attention: less memory for the KV cache
# --jinja       use the model's own chat template (needed for gpt-oss and structured output)
# --metrics     expose /metrics so the bake-off can read tokens/s
param(
    [Parameter(Mandatory = $true)][string]$Model,
    [int]$Port = 8080,
    [int]$Context = 16384,
    [int]$Parallel = 1,              # concurrent requests (slots); each slot gets its own -Context tokens
    [int]$ReasoningBudget = -1,      # -1 = unlimited; N = cap thinking at N tokens (see bakeoff_all.ps1)
    [switch]$Embedding
)
$exe = "$env:USERPROFILE\llama.cpp\b13591\llama-server.exe"
$path = Join-Path "$env:USERPROFILE\models" $Model
$args = @('-m', $path, '-ngl', '999', '-c', ($Context * $Parallel), '--port', $Port, '-fa', 'on', '--metrics')
# -b/-ub 2048: an embedding input must fit in one physical batch (default 512 tokens)
if ($Embedding) { $args += @('--embedding', '--pooling', 'mean', '-b', '2048', '-ub', '2048') } else { $args += @('--jinja', '--parallel', $Parallel, '--reasoning-budget', $ReasoningBudget) }
# Restart whenever it exits: llama-server crashed once (access violation) 55 min
# into an experiment. Clients retry for 3 min, so a restart costs a few seconds.
# Ctrl-C stops the server and this loop.
while ($true) {
    & $exe @args
    Write-Host "llama-server exited with code $LASTEXITCODE at $(Get-Date -Format HH:mm:ss); restarting in 3 s"
    Start-Sleep -Seconds 3
}
