#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT_DIR"

if [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY="python3"
else
  echo "[!] Python 3 not found. Create .venv first: python3 -m venv .venv && .venv/bin/pip install -e ." >&2
  exit 1
fi

export PYTHONUNBUFFERED=1
export PYTHONIOENCODING=utf-8
export KINGOGPT_SERVER_HOST="${KINGOGPT_SERVER_HOST:-127.0.0.1}"
export KINGOGPT_SERVER_PORT="${KINGOGPT_SERVER_PORT:-8000}"
export KINGOGPT_THREAD_MODE="${KINGOGPT_THREAD_MODE:-single}"

"$PY" -u scripts/ensure_apikey.py

echo "============================================================"
echo " KingoGPT v2 API Server"
echo " - Local URL : http://${KINGOGPT_SERVER_HOST}:${KINGOGPT_SERVER_PORT} (or /v1)"
echo " - Models    : gpt-6.1-sol, gpt-6.1-terra, gpt-6-luna, gpt-4.1, gpt-5.2"
echo "============================================================"
echo "[*] Starting server... Press Ctrl+C to stop."
echo "------------------------------------------------------------"
exec "$PY" -u -m kingogpt.openai_server
