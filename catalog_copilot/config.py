"""Runtime configuration.

Read once at startup and pass explicitly. Env parsing lives here so no other
module has to know about `os.environ`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent

# Loading .env here (not in every entry point) keeps CLI, tests and the future
# MCP server consistent.
load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    provider: str = "gemini"
    api_key: str | None = None
    llm_model: str = "gemini-2.5-flash"
    offline: bool = False

    @classmethod
    def from_env(cls) -> "Settings":
        provider = os.getenv("CATALOG_PROVIDER", "gemini").strip().lower()
        offline = os.getenv("CATALOG_OFFLINE", "0").strip().lower() in {"1", "true", "yes"}

        if provider == "openrouter":
            api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("CATALOG_API_KEY")
            default_model = "google/gemini-2.5-flash"
        else:
            api_key = os.getenv("GEMINI_API_KEY") or os.getenv("CATALOG_API_KEY")
            default_model = "gemini-2.5-flash"

        return cls(
            provider=provider,
            api_key=api_key,
            llm_model=os.getenv("CATALOG_LLM_MODEL", default_model),
            offline=offline,
        )
