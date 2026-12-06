"""Secure configuration loading.

The OpenAI API key is read ONLY from a local ``.env`` file (or the process
environment). It is never requested in, sent to, or displayed by the browser.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Project root = folder that contains app.py and the .env file.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
SAMPLES_DIR = PROJECT_ROOT / "samples"

# Placeholder shipped in .env.example. Treated as "not configured".
_PLACEHOLDER_PREFIX = "sk-your-"

# Fixed model configuration required by the application.
MODEL_ID = "gpt-4o-mini"
FENCE_OUTPUT = True
USE_SCHEMA_CONSTRAINTS = False


@dataclass(frozen=True)
class KeyStatus:
    """Result of checking whether a usable API key is available."""

    ok: bool
    message: str


def load_environment() -> None:
    """Load variables from the project's .env file into ``os.environ``.

    ``override=False`` lets a key already exported in the shell take
    precedence, which is the usual convention for CI and servers.
    """
    load_dotenv(dotenv_path=ENV_PATH, override=False)


def get_openai_api_key() -> str | None:
    """Return the configured OpenAI key, or ``None`` if missing/placeholder."""
    key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not key or key.startswith(_PLACEHOLDER_PREFIX):
        return None
    return key


def check_api_key() -> KeyStatus:
    """Describe the key state for the UI without ever revealing the key."""
    if get_openai_api_key():
        return KeyStatus(True, "OpenAI key loaded from .env")
    if not ENV_PATH.exists():
        return KeyStatus(
            False,
            "No .env file found. Copy .env.example to .env and add your "
            "OPENAI_API_KEY.",
        )
    return KeyStatus(
        False,
        "OPENAI_API_KEY in .env is empty or still the placeholder value.",
    )
