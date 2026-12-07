"""Rate limits must be atomic across buckets and survive window rollover."""

from __future__ import annotations

from types import SimpleNamespace

from catalog_copilot.config import RateLimits
from catalog_copilot.ratelimit import RateLimiter, client_ip


class Clock:
    def __init__(self, now: float = 1_000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def only(**overrides) -> RateLimits:
    """Every bucket off except the ones a test names."""
    fields = {
        "ask_per_ip_hour": 0,
        "ask_per_ip_day": 0,
        "ask_global_minute": 0,
        "ask_global_hour": 0,
        "ask_global_day": 0,
        "search_per_ip_hour": 0,
        "search_per_ip_day": 0,
        "search_global_minute": 0,
        "search_global_hour": 0,
        "search_global_day": 0,
    }
    fields.update(overrides)
    return RateLimits(**fields)


def test_per_ip_hour_allows_then_blocks_then_resets():
    clock = Clock()
    limiter = RateLimiter(only(ask_per_ip_hour=2), clock=clock)

    assert limiter.check("203.0.113.4", "ask").allowed
    assert limiter.check("203.0.113.4", "ask").allowed

    denied = limiter.check("203.0.113.4", "ask")
    assert not denied.allowed
    assert denied.retry_after == 3600
    assert "2 agent questions per hour" in denied.message

    clock.advance(3_601)
    assert limiter.check("203.0.113.4", "ask").allowed


def test_per_ip_buckets_are_independent():
    clock = Clock()
    limiter = RateLimiter(only(ask_per_ip_hour=1), clock=clock)

    assert limiter.check("203.0.113.4", "ask").allowed
    assert not limiter.check("203.0.113.4", "ask").allowed
    assert limiter.check("203.0.113.5", "ask").allowed


def test_global_budget_blocks_different_visitors():
    clock = Clock()
    limiter = RateLimiter(only(ask_global_hour=2), clock=clock)

    assert limiter.check("203.0.113.4", "ask").allowed
    assert limiter.check("203.0.113.5", "ask").allowed

    denied = limiter.check("203.0.113.6", "ask")
    assert not denied.allowed
    assert "shared limit of 2 agent questions per hour" in denied.message


def test_denied_request_does_not_consume_the_buckets_that_had_room():
    clock = Clock()
    limiter = RateLimiter(only(ask_per_ip_hour=5, ask_global_hour=1), clock=clock)

    assert limiter.check("203.0.113.4", "ask").allowed
    assert not limiter.check("203.0.113.5", "ask").allowed

    # The global bucket is still full, and the rejected visitor did not spend
    # one of their own five hourly requests.
    clock.advance(3_601)
    assert limiter.check("203.0.113.5", "ask").allowed


def test_day_window_is_longer_than_the_hour_window():
    clock = Clock()
    limiter = RateLimiter(only(ask_per_ip_day=1), clock=clock)

    assert limiter.check("203.0.113.4", "ask").allowed
    clock.advance(3_601)
    assert not limiter.check("203.0.113.4", "ask").allowed

    clock.advance(86_400)
    assert limiter.check("203.0.113.4", "ask").allowed


def test_zero_disables_a_bucket():
    clock = Clock()
    limiter = RateLimiter(only(), clock=clock)

    for _ in range(200):
        assert limiter.check("203.0.113.4", "ask").allowed


def test_search_and_ask_have_separate_budgets():
    clock = Clock()
    limiter = RateLimiter(
        only(ask_per_ip_hour=1, search_per_ip_hour=2),
        clock=clock,
    )

    assert limiter.check("203.0.113.4", "ask").allowed
    assert not limiter.check("203.0.113.4", "ask").allowed
    assert limiter.check("203.0.113.4", "search").allowed
    assert limiter.check("203.0.113.4", "search").allowed
    assert not limiter.check("203.0.113.4", "search").allowed


def test_client_ip_prefers_the_proxy_appended_address():
    request = SimpleNamespace(
        headers={"x-forwarded-for": "198.51.100.9, 203.0.113.7"},
        client=SimpleNamespace(host="10.0.0.2"),
    )
    assert client_ip(request) == "203.0.113.7"

    direct = SimpleNamespace(headers={}, client=SimpleNamespace(host="203.0.113.8"))
    assert client_ip(direct) == "203.0.113.8"
