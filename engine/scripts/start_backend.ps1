$ErrorActionPreference = "Stop"

Set-Location (Split-Path $PSScriptRoot -Parent)

$python = (Resolve-Path ".venv\Scripts\python.exe").Path

$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:TOKENIZERS_PARALLELISM = "false"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$env:PYTHONUNBUFFERED = "1"

Write-Host "Starting VeritasAI backend..."
Write-Host "Swagger: http://127.0.0.1:8000/docs"

& $python -m uvicorn backend.main:app `
    --host 127.0.0.1 `
    --port 8000 `
    --workers 1

if ($LASTEXITCODE -ne 0) {
    throw "Backend exited with an error."
}
