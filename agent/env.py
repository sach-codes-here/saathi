"""Environment and HTTP setup shared by every entry point."""

import os
import ssl
from pathlib import Path

import httpx
import truststore


def load_env(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def require(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"Set {name} in the environment or in .env.")
    return value


def http_client(timeout: float = 60) -> httpx.Client:
    # Homebrew Python trusts certifi only. Use the OS certificate store so
    # verification still succeeds when a local proxy CA is installed.
    return httpx.Client(verify=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT), timeout=timeout)


def redact(text: str) -> str:
    for name in ("SARVAM_API_KEY", "CLOSED_API_KEY"):
        secret = os.environ.get(name)
        if secret:
            text = text.replace(secret, "[redacted]")
    return text
