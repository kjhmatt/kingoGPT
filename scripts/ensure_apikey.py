"""Interactive helper to register or update the local KingoGPT server API key."""

from __future__ import annotations

import argparse
import os
import secrets
import sys
import tempfile
from pathlib import Path


KEY_FILE = Path(__file__).resolve().parent.parent / "state" / "api_key.txt"


def configure_utf8() -> None:
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def mask_key(key: str) -> str:
    if len(key) <= 8:
        return "*" * len(key)
    return f"{key[:4]}...{key[-4:]} (length: {len(key)})"


def write_private_key_file(path: Path, key: str) -> None:
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".apikey-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            if hasattr(os, "fchmod"):
                os.fchmod(stream.fileno(), 0o600)
            stream.write(key + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def main() -> int:
    configure_utf8()
    parser = argparse.ArgumentParser(description="Register or update local KingoGPT server API key.")
    parser.add_argument("--force", action="store_true", help="Prompt even if an API key already exists.")
    args = parser.parse_args()

    existing = KEY_FILE.read_text(encoding="utf-8").strip() if KEY_FILE.exists() else ""
    if existing and not args.force:
        print(f"[*] Registered API key found: {mask_key(existing)}")
        return 0

    print("=" * 60)
    print(" [KingoGPT Local Server API Key Setup]")
    if existing:
        print(f" Current key: {mask_key(existing)}")
    print(" - Enter your desired API key and press Enter.")
    print(" - Or press Enter with no input to generate a random key (sk-kingo-...).")
    print("=" * 60)

    try:
        entered = input("Enter API Key > ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n[!] Cancelled.", file=sys.stderr)
        return 1

    if not entered:
        entered = f"sk-kingo-{secrets.token_urlsafe(24)}"
        print(f"\n[*] Generated API Key (copy and save this):\n    {entered}\n")

    write_private_key_file(KEY_FILE, entered)
    print(f"[+] Saved to: {KEY_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
