"""Runtime configuration.

Read once at startup and pass explicitly. Env parsing lives here so no other
module has to know about `os.environ`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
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
    pgvector_dsn: str | None = field(default=None, repr=False)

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
            pgvector_dsn=os.getenv("CATALOG_PGVECTOR_DSN"),
        )


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(0, int(raw))
    except ValueError:
        return default


@dataclass(frozen=True)
class RateLimits:
    """Request budgets for the public demo.

    A zero disables that bucket. The per-IP limits stop one visitor from
    draining the shared free-tier key; the global limits protect the Gemini
    quota itself, because every visitor uses the same key.
    """

    ask_per_ip_hour: int = 10
    ask_per_ip_day: int = 30
    ask_global_minute: int = 8
    ask_global_hour: int = 60
    ask_global_day: int = 150

    search_per_ip_hour: int = 60
    search_per_ip_day: int = 200
    search_global_minute: int = 30
    search_global_hour: int = 300
    search_global_day: int = 1000

    @classmethod
    def from_env(cls) -> "RateLimits":
        return cls(
            ask_per_ip_hour=_int_env("CATALOG_ASK_PER_IP_HOUR", 10),
            ask_per_ip_day=_int_env("CATALOG_ASK_PER_IP_DAY", 30),
            ask_global_minute=_int_env("CATALOG_ASK_GLOBAL_MINUTE", 8),
            ask_global_hour=_int_env("CATALOG_ASK_GLOBAL_HOUR", 60),
            ask_global_day=_int_env("CATALOG_ASK_GLOBAL_DAY", 150),
            search_per_ip_hour=_int_env("CATALOG_SEARCH_PER_IP_HOUR", 60),
            search_per_ip_day=_int_env("CATALOG_SEARCH_PER_IP_DAY", 200),
            search_global_minute=_int_env("CATALOG_SEARCH_GLOBAL_MINUTE", 30),
            search_global_hour=_int_env("CATALOG_SEARCH_GLOBAL_HOUR", 300),
            search_global_day=_int_env("CATALOG_SEARCH_GLOBAL_DAY", 1000),
        )
