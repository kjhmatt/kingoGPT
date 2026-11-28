@echo off
title KingoGPT Token Refresh
cd /d "%~dp0..\.."
set PYTHONIOENCODING=utf-8
echo ============================================================
echo  KingoGPT Token Refresh
echo ============================================================
".venv\Scripts\python.exe" -u -m kingogpt.token_capture --cache-file state/kingogpt_token_cache.json --config-file state/kingogpt_config.json --profile-dir state/kingogpt_chrome_profile
pause
