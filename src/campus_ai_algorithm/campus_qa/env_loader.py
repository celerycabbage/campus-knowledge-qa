"""Small dependency-free loader for local development environment variables."""

from __future__ import annotations

import os
from pathlib import Path


def load_local_env(path: Path) -> None:
    """Load KEY=VALUE pairs without overriding explicit shell variables."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        text = line.strip()
        if not text or text.startswith("#") or "=" not in text:
            continue
        key, value = text.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
