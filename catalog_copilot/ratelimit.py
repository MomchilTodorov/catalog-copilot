"""Request budgets for the public demo.

The free Gemini key is shared by every visitor, so two different limits matter:

* per-visitor limits stop one browser from draining the key;
* global limits stop all visitors together from exceeding the quota.

Both are sliding windows kept in memory. That is deliberate: the demo has one
process, no database, and a free host that sleeps. A redeploy or a wake-up
resets the counters, which is acceptable for a demo but not a security control.
Use `CATALOG_APP_AUTH` when the link must actually be private.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import math
import threading
import time
from typing import Callable

from .config import RateLimits


@dataclass(frozen=True)
class Decision:
    allowed: bool
    message: str = ""
    retry_after: int = 0


@dataclass(frozen=True)
class _Bucket:
    key: str
    maximum: int
    window: float
    period: str
    global_scope: bool


def client_ip(request) -> str:
    """Best-effort client address behind a hosting proxy.

    Render appends the peer address to `X-Forwarded-For`; the leftmost entries
    are client-supplied and spoofable, so use the rightmost one.
    """
    headers = getattr(request, "headers", None)
    forwarded = (headers.get("x-forwarded-for", "") if headers is not None else "") or ""
    parts = [part.strip() for part in forwarded.split(",") if part.strip()]
    if parts:
        return parts[-1]
    client = getattr(request, "client", None)
    return getattr(client, "host", None) or "unknown"


def _client_key(ip: str) -> str:
    # Keep raw addresses out of process memory and out of any future log line.
    return hashlib.sha256(ip.encode("utf-8")).hexdigest()[:16]


def _period(seconds: float) -> str:
    if seconds <= 60:
        return "minute"
    if seconds <= 3600:
        return "hour"
    return "day"


def _duration(seconds: int) -> str:
    if seconds < 60:
        return f"{seconds} seconds"
    minutes = math.ceil(seconds / 60)
    return f"{minutes} minute" if minutes == 1 else f"{minutes} minutes"


class RateLimiter:
    """Sliding-window limiter over per-client and global buckets."""

    def __init__(
        self,
        limits: RateLimits | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        max_keys: int = 4096,
    ):
        self.limits = limits or RateLimits()
        self._clock = clock
        self._max_keys = max_keys
        self._lock = threading.Lock()
        self._events: dict[str, deque[float]] = {}

    def check(self, client: str, action: str) -> Decision:
        """Consume one request if every applicable bucket has room."""
        now = self._clock()
        buckets = self._buckets(_client_key(client), action)
        with self._lock:
            for bucket in buckets:
                if bucket.maximum <= 0:
                    continue
                events = self._events.get(bucket.key)
                if not events:
                    continue
                cutoff = now - bucket.window
                while events and events[0] <= cutoff:
                    events.popleft()
                if len(events) >= bucket.maximum:
                    retry = max(1, math.ceil(events[0] + bucket.window - now))
                    return Decision(
                        allowed=False,
                        message=self._message(bucket, action, retry),
                        retry_after=retry,
                    )

            for bucket in buckets:
                if bucket.maximum <= 0:
                    continue
                self._events.setdefault(bucket.key, deque()).append(now)
            self._prune(now)
            return Decision(allowed=True)

    def _buckets(self, client: str, action: str) -> list[_Bucket]:
        if action == "ask":
            return [
                _Bucket(f"ask:ip:{client}:hour", self.limits.ask_per_ip_hour, 3600, "hour", False),
                _Bucket(f"ask:ip:{client}:day", self.limits.ask_per_ip_day, 86400, "day", False),
                _Bucket("ask:global:minute", self.limits.ask_global_minute, 60, "minute", True),
                _Bucket("ask:global:hour", self.limits.ask_global_hour, 3600, "hour", True),
                _Bucket("ask:global:day", self.limits.ask_global_day, 86400, "day", True),
            ]
        if action == "search":
            return [
                _Bucket(
                    f"search:ip:{client}:hour",
                    self.limits.search_per_ip_hour,
                    3600,
                    "hour",
                    False,
                ),
                _Bucket(
                    f"search:ip:{client}:day",
                    self.limits.search_per_ip_day,
                    86400,
                    "day",
                    False,
                ),
                _Bucket(
                    "search:global:minute",
                    self.limits.search_global_minute,
                    60,
                    "minute",
                    True,
                ),
                _Bucket(
                    "search:global:hour",
                    self.limits.search_global_hour,
                    3600,
                    "hour",
                    True,
                ),
                _Bucket(
                    "search:global:day",
                    self.limits.search_global_day,
                    86400,
                    "day",
                    True,
                ),
            ]
        raise ValueError(f"unknown rate-limit action: {action}")

    @staticmethod
    def _message(bucket: _Bucket, action: str, retry: int) -> str:
        noun = "agent questions" if action == "ask" else "searches"
        wait = _duration(retry)
        if bucket.global_scope:
            return (
                f"The demo has reached its shared limit of {bucket.maximum} {noun} "
                f"per {bucket.period}. Try again in {wait}."
            )
        return (
            f"This demo allows {bucket.maximum} {noun} per {bucket.period} per "
            f"visitor. Try again in {wait}."
        )

    def _prune(self, now: float) -> None:
        """Drop empty and stale buckets; cap memory if many addresses appear."""
        stale = [
            key
            for key, events in self._events.items()
            if not events or events[-1] <= now - 86400
        ]
        for key in stale:
            del self._events[key]
        if len(self._events) <= self._max_keys:
            return
        newest = sorted(self._events.items(), key=lambda item: item[1][-1], reverse=True)
        self._events = dict(newest[: self._max_keys // 2])
