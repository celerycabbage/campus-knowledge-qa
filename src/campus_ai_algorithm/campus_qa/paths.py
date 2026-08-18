"""Canonical filesystem paths for the Campus QA package."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def config_dir() -> Path:
    """Return the externalized Campus QA configuration directory."""
    explicit = os.getenv("QA_CONFIG_DIR")
    if explicit:
        return Path(explicit).expanduser().resolve()
    return PROJECT_ROOT / "config"


def campus_qa_config_path(file_name: str) -> Path:
    return config_dir() / file_name
