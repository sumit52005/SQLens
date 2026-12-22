@echo off
title SQLens Launcher
echo ========================================================
echo        Starting SQLens Intelligence Platform
echo ========================================================
echo.

REM 1. Start FastAPI Backend in background window
echo Starting Backend Server on http://127.0.0.1:8000 ...
start "SQLens Backend (FastAPI)" cmd /k ".\backend\venv\Scripts\uvicorn.exe app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload"

REM 2. Start Vite Frontend in background window
echo Starting Frontend Server on http://localhost:5173 ...
start "SQLens Frontend (Vite)" cmd /k "npm run dev:frontend"

echo.
echo Waiting for servers to initialize...
timeout /t 3 /nobreak >nul

REM 3. Launch Web Browser
echo Opening http://localhost:5173 in browser...
start http://localhost:5173

echo.
echo ========================================================
echo SQLens is now running! Keep the terminal windows open.
echo Frontend: http://localhost:5173
echo Backend API Docs: http://127.0.0.1:8000/docs
echo ========================================================

