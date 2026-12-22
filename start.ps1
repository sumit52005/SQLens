# SQLens Launch Script for PowerShell
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "       Starting SQLens Intelligence Platform" -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host ""

# 1. Start Backend Server
Write-Host "Starting Backend Server on http://127.0.0.1:8000 ..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Write-Host '--- SQLens Backend Server ---' -ForegroundColor Cyan; `$env:PYTHONPATH='backend'; .\backend\venv\Scripts\uvicorn.exe app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload"

# 2. Start Frontend Server
Write-Host "Starting Frontend Server on http://localhost:5173 ..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Write-Host '--- SQLens Frontend (Vite) ---' -ForegroundColor Cyan; npm run dev:frontend"

# Wait for servers
Start-Sleep -Seconds 3

# 3. Open Browser
Write-Host "Opening http://localhost:5173 in browser..." -ForegroundColor Yellow
Start-Process "http://localhost:5173"

Write-Host ""
Write-Host "SQLens is running! You can access it at:" -ForegroundColor Cyan
Write-Host "  Web App:  http://localhost:5173" -ForegroundColor White
Write-Host "  API Docs: http://127.0.0.1:8000/docs" -ForegroundColor White

