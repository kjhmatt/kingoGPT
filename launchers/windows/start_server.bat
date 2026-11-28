@echo off
chcp 65001 > nul
title KingoGPT v2 API Server (127.0.0.1:8000)
cd /d "%~dp0..\.."

set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
set KINGOGPT_SERVER_HOST=127.0.0.1
set KINGOGPT_SERVER_PORT=8000
set KINGOGPT_THREAD_MODE=single

if not exist ".venv\Scripts\python.exe" (
    echo [!] .venv not found. Run: python -m venv .venv ^&^& .venv\Scripts\pip install -e .
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -u scripts\ensure_apikey.py
if %ERRORLEVEL% NEQ 0 (
    pause
    exit /b 1
)

echo ============================================================
echo  KingoGPT v2 API Server
echo  - Local URL : http://127.0.0.1:8000  (or /v1)
echo  - Models    : gpt-6.1-sol, gpt-6.1-terra, gpt-6-luna, gpt-4.1, gpt-5.2
echo ============================================================
echo [*] Starting server... Press Ctrl+C to stop.
echo ------------------------------------------------------------
".venv\Scripts\python.exe" -u -m kingogpt.openai_server
echo ------------------------------------------------------------
echo [!] Server stopped.
pause
