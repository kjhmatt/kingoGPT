#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT_DIR"
PY=".venv/bin/python"
[ -x "$PY" ] || PY="python3"
exec "$PY" -u scripts/ensure_apikey.py --force
