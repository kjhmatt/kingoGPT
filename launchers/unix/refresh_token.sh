#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT_DIR"
PY=".venv/bin/python"
[ -x "$PY" ] || PY="python3"
exec "$PY" -u -m kingogpt.token_capture --cache-file state/kingogpt_token_cache.json --config-file state/kingogpt_config.json --profile-dir state/kingogpt_chrome_profile
