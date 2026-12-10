# Launch the MLflow UI backed by the local sqlite tracking database.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts/mlflow_ui.ps1 [-Port 5000]
#
# The database is created by training at `logs/mlflow.db`.
param(
    [int]$Port = 5000
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
New-Item -ItemType Directory -Force -Path "logs" | Out-Null

uv run mlflow ui `
    --backend-store-uri "sqlite:///logs/mlflow.db" `
    --host "127.0.0.1" `
    --port $Port
