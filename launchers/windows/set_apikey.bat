@echo off
chcp 65001 > nul
title KingoGPT API Key Setup
cd /d "%~dp0..\.."
set PYTHONIOENCODING=utf-8
".venv\Scripts\python.exe" -u scripts\ensure_apikey.py --force
pause
