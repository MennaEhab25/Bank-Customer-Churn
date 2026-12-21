# One-click launcher for the live discussion demo (Streamlit + FastAPI)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "Starting FastAPI on http://127.0.0.1:8000/docs ..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$Root\src'; python -m uvicorn api:app --reload --port 8000"

Write-Host "Starting Streamlit on http://localhost:8501 ..." -ForegroundColor Green
Set-Location $Root
python -m streamlit run app/app.py
