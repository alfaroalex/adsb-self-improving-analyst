# Keep the ADS-B recording running: restart capture whenever it exits
# (USB stall watchdog, device unplugged and replugged, crash). Ctrl+C twice to stop.
$py = "$env:USERPROFILE\.venvs\sia\Scripts\python.exe"
while ($true) {
    & $py -m sia.capture
    Write-Host "$(Get-Date -Format HH:mm:ss)  capture exited with code $LASTEXITCODE; restarting in 3 s"
    Start-Sleep -Seconds 3
}
