$ErrorActionPreference = "Stop"

Set-Location (Split-Path $PSScriptRoot -Parent)

$health = Invoke-RestMethod `
    "http://127.0.0.1:8000/api/v1/health" `
    -TimeoutSec 5

if (
    $health.project -ne "VeritasAI" -or
    $health.status -ne "READY"
) {
    throw "Start the VeritasAI backend first."
}

Set-Location frontend

Write-Host "VeritasAI dashboard: http://127.0.0.1:5173"

npm.cmd run dev

if ($LASTEXITCODE -ne 0) {
    throw "Frontend exited with an error."
}
