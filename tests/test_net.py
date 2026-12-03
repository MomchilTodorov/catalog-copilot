from __future__ import annotations

import httpx

from catalog_copilot.net import post_with_retry, retry_delay


def response(status: int, text: str = "", headers: dict | None = None) -> httpx.Response:
    return httpx.Response(
        status,
        text=text,
        headers=headers or {},
        request=httpx.Request("POST", "http://example.test"),
    )


class FakeClient:
    def __init__(self, responses: list[httpx.Response]):
        self._responses = list(responses)
        self.calls = 0

    async def post(self, *args, **kwargs) -> httpx.Response:
        self.calls += 1
        return self._responses.pop(0) if len(self._responses) > 1 else self._responses[0]


async def test_retries_a_429_then_returns_the_success():
    client = FakeClient(
        [response(429, "quota", {"retry-after": "0"}), response(200, '{"ok": true}')]
    )

    result = await post_with_retry(client, "http://example.test", base_delay=0, attempts=3)

    assert result.status_code == 200
    assert client.calls == 2


async def test_gives_up_after_the_attempt_budget():
    client = FakeClient([response(503, "busy", {"retry-after": "0"})])

    result = await post_with_retry(client, "http://example.test", base_delay=0, attempts=3)

    assert result.status_code == 503
    assert client.calls == 3


async def test_non_retryable_errors_return_immediately():
    client = FakeClient([response(400, "bad request"), response(200, "unused")])

    result = await post_with_retry(client, "http://example.test", base_delay=0)

    assert result.status_code == 400
    assert client.calls == 1


def test_retry_delay_prefers_the_header():
    assert retry_delay(response(429, "", {"retry-after": "7"}), fallback=30) == 7


def test_retry_delay_parses_the_message_when_there_is_no_header():
    assert retry_delay(response(429, "Please retry in 12.5s."), fallback=30) == 12.5


def test_retry_delay_falls_back_and_caps():
    assert retry_delay(response(500, ""), fallback=99) == 60
