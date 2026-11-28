# KingoGPT v2 Gateway & Agent

KingoGPT provides a Python client, an OpenAI-compatible HTTP gateway for the SKKU KingoGPT v2 web service, and a resumable workspace agent.

## Features

- **KingoGPT v2 Multi-Model Routing**: Supports individual v2 models (`gpt-6.1-sol`, `gpt-6.1-terra`, `gpt-6-luna`, `gpt-4.1`, `gpt-5.2`, `deep-research`) and short aliases (`sol`, `terra`, `luna`).
- **Two-Step Athena M2 Streaming & Auto Token Refresh**: Uses `POST /v2/athena/chats/m2/queries` + `GET /v2/athena/chats/m2/queries/{thread_id}` SSE with automatic Playwright SSO / refresh-token recovery.
- **Per-Run Single Chat Session**: Starts a fresh KingoGPT chat thread on each server launch and reuses that single `chat_threads_id` across subsequent requests (including model switches) until restart or `POST /v1/chat/reset`.
- **Image & File Upload Support**: Accepts OpenAI `image_url`, `input_image`, `file`, `input_file`, and `POST /v1/files`, uploading attachments to KingoGPT Datahub (`/v2/datahub/chats/logs/files`).
- **Agent / Tool-Calling Relay**: Converts OpenAI `tools` / `tool_calls` for Chat Completions and Responses APIs with compact schema/delta prompting and `# no` code-block normalization.
- **Cross-Platform Launchers & Timestamped Logs**: Includes `launchers/windows/` (`.bat`) and `launchers/unix/` (`.sh`, `.command`) scripts and `YYYY-MM-DD HH:MM:SS` formatted server/access logs.

---

## Installation

Python 3.10 or newer is required.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

python -m pip install -e .
python -m playwright install chromium
```

For the workspace agent and test suite:

```bash
python -m pip install -e ".[agent,test]"
```

---

## Configure KingoGPT Credentials

Create `state/kingogpt_config.json` locally with your SKKU Kingo credentials. The `state/` directory holds credentials, token caches, browser profiles, and your local API key (`state/api_key.txt`), and is excluded from Git.

```json
{
  "id": "your-kingo-id",
  "password": "your-password"
}
```

Manual token capture (optional — the server also refreshes automatically when needed):

```bash
# Windows
launchers\windows\refresh_token.bat

# macOS / Linux
chmod +x launchers/unix/*.sh launchers/unix/*.command
./launchers/unix/refresh_token.sh
```

---

## Run the OpenAI-Compatible Server

### Using OS Launchers (Recommended)

- **Windows**: Double-click or run `launchers\windows\start_server.bat`
  - Change API key anytime: `launchers\windows\set_apikey.bat`
- **macOS / Linux**:
  - Terminal: `./launchers/unix/start_server.sh`
  - macOS Finder: double-click `launchers/unix/start_server.command`
  - Change API key anytime: `./launchers/unix/set_apikey.sh`

On first launch, if `state/api_key.txt` does not exist, you will be prompted to enter your own server API key (or press Enter to auto-generate a `sk-kingo-...` key).

### Running Directly via CLI

```bash
export KINGOGPT_SERVER_API_KEY="replace-with-a-secret"
export KINGOGPT_SERVER_HOST="127.0.0.1"
export KINGOGPT_SERVER_PORT="8000"
kingogpt-openai-server
```

### Supported Models

| Model ID | Short Aliases | Upstream Deployment |
| :--- | :--- | :--- |
| `gpt-6.1-sol` | `6.1-sol`, `sol` | `gpt-6.1-sol` |
| `gpt-6.1-terra` | `6.1-terra`, `terra` | `gpt-6.1-terra` |
| `gpt-6-luna` | `6.1-luna`, `luna` | `gpt-6-luna` |
| `gpt-4.1` | `4.1` | `gpt-4.1-gs-2025-04-14` |
| `gpt-5.2` | `5.2` | `gpt-5.2-gs-2025-12-11` |
| `deep-research` | `Deep Research` | `o3-deep-research-gs-2025-06-26` |

### Endpoints

All API routes work both with and without the `/v1` prefix:
- `GET /`, `GET /health`
- `GET /v1/models`, `GET /models`
- `POST /v1/chat/completions`, `POST /chat/completions`
- `POST /v1/responses`, `POST /responses`
- `POST /v1/files`, `POST /files`
- `POST /v1/chat/reset`, `POST /chat/reset` (starts a new KingoGPT chat thread)

Set `KINGOGPT_THREAD_MODE=stateless` if you want isolated per-request threads instead of reusing one thread per server run.

---

## Python Client Example

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="your-server-api-key",
)

resp = client.chat.completions.create(
    model="gpt-6.1-sol",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(resp.choices[0].message.content)
```

---

## Run the Workspace Agent

```bash
kingogpt-agent --local --workspace /path/to/project "Explain this project"
kingogpt-agent --local --workspace /path/to/project --allow-write \
  --exec ask --verify-command "python -m unittest discover -s tests -q" \
  "Review the code, fix a bug, and verify the change"
```

---

## Tests

```bash
python -m unittest discover -s tests -v
```

Unit tests use temporary workspaces and mocked upstream responses. Scripts under `scripts/` (`openai_smoke_probe.py`, etc.) make live requests when run manually.
