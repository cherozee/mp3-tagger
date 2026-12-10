"""Configuration loading and validation."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_CONFIDENCE_THRESHOLD = 0.65
DEFAULT_REQUEST_TIMEOUT = 15.0
DEFAULT_SEARCH_LIMIT = 5


class ConfigError(RuntimeError):
    """Raised when required Spotify configuration is missing or invalid."""


@dataclass(frozen=True)
class AppConfig:
    """Runtime configuration for Spotify API access and matching."""

    client_id: str
    client_secret: str
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT
    search_limit: int = DEFAULT_SEARCH_LIMIT


def load_config(
    env_path: Path | None = None,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> AppConfig:
    """Load Spotify credentials from environment variables or a .env file."""
    if env_path is not None:
        load_dotenv(dotenv_path=env_path, override=False)
    else:
        load_dotenv(override=False)

    client_id = os.getenv("SPOTIFY_CLIENT_ID", "").strip()
    client_secret = os.getenv("SPOTIFY_CLIENT_SECRET", "").strip()

    missing = []
    if not client_id:
        missing.append("SPOTIFY_CLIENT_ID")
    if not client_secret:
        missing.append("SPOTIFY_CLIENT_SECRET")

    if missing:
        joined = ", ".join(missing)
        raise ConfigError(
            f"Missing required environment variable(s): {joined}. "
            "Set them in your environment or in a local .env file (see .env.example)."
        )

    if not 0.0 <= threshold <= 1.0:
        raise ConfigError(f"Confidence threshold must be between 0.0 and 1.0, got {threshold}.")

    return AppConfig(
        client_id=client_id,
        client_secret=client_secret,
        confidence_threshold=threshold,
    )
