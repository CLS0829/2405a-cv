# Wait until the local workbench health endpoint is ready, then open the browser.
# If it does not become ready within the timeout, exit silently (the .bat window
# stays open so the user can read the real uvicorn error).
param(
    [string]$Url = "http://127.0.0.1:8000",
    [int]$TimeoutSec = 120,
    [int]$IntervalSec = 1
)

$health = $Url.TrimEnd('/') + "/api/health"
$deadline = (Get-Date).AddSeconds($TimeoutSec)

while ((Get-Date) -lt $deadline) {
    try {
        Invoke-RestMethod -Uri $health -TimeoutSec 2 | Out-Null
        Start-Process $Url | Out-Null
        exit 0
    } catch {
        Start-Sleep -Seconds $IntervalSec
    }
}

exit 1
