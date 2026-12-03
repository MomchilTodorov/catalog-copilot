"""HTTP retry helper.

Free tiers rate-limit aggressively (Gemini flash-lite: ~15 requests/minute), and
a 16-item batch will hit that on the second command. Production code backs off
and retries; demos crash. This is the difference.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any

import httpx

RETRY_STATUSES = {429, 500, 502, 503, 504}
_RETRY_IN_RE = re.compile(r"retry in ([\d.]+)\s*s", re.I)


def retry_delay(resp: httpx.Response, fallback: float) -> float:
    """Prefer the server's own hint: Retry-After, then 'Please retry in 12.3s'."""
    header = resp.headers.get("retry-after")
    if header:
        try:
            return min(float(header), 60.0)
        except ValueError:
            pass
    match = _RETRY_IN_RE.search(resp.text or "")
    if match:
        return min(float(match.group(1)), 60.0)
    return min(fallback, 60.0)


async def post_with_retry(
    client: httpx.AsyncClient,
    url: str,
    *,
    json: Any = None,
    params: dict[str, str] | None = None,
    headers: dict[str, str] | None = None,
    attempts: int = 5,
    base_delay: float = 2.0,
) -> httpx.Response:
    resp = await client.post(url, json=json, params=params, headers=headers)
    for attempt in range(1, attempts):
        if resp.status_code not in RETRY_STATUSES:
            return resp
        await asyncio.sleep(retry_delay(resp, base_delay * (2 ** (attempt - 1))))
        resp = await client.post(url, json=json, params=params, headers=headers)
    return resp
