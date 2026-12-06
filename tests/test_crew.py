"""The CrewAI wrapper, without a model call.

The crew itself is exercised by `scripts/compare_frameworks.py`; these tests
cover the parts that do not need an API key: the sync tool wrappers and the
evidence helpers the eval depends on.
"""

from __future__ import annotations

import pytest

pytest.importorskip("crewai")

from catalog_copilot.crew import _cited, _prices, _retry_delay, make_tools


class FakeTools:
    def __init__(self, result: dict | None = None):
        self.calls: list[tuple[str, dict]] = []
        self.result = result or {"results": [{"id": "p1", "price_usd": 10.0}]}

    async def call(self, name: str, args: dict) -> dict:
        self.calls.append((name, args))
        return self.result


def test_tools_delegate_and_log_evidence():
    tools = FakeTools()
    log: list[dict] = []
    wrapped = make_tools(tools, log)  # type: ignore[arg-type]

    assert [tool.name for tool in wrapped] == [
        "search_catalog",
        "get_product",
        "compare_products",
        "list_categories",
    ]

    output = wrapped[0].run(query="desk lamp")

    assert '"p1"' in output
    assert tools.calls == [("search_catalog", {"query": "desk lamp", "k": 5})]
    assert log == [{"tool": "search_catalog", "result": tools.result}]


def test_empty_filter_defaults_are_not_forwarded():
    tools = FakeTools()
    wrapped = make_tools(tools, [])

    wrapped[0].run(query="desk lamp", category="  ", max_price=0.0)

    assert tools.calls == [("search_catalog", {"query": "desk lamp", "k": 5})]


def test_evidence_helpers_dedupe_and_read_ranges():
    log = [
        {"tool": "search_catalog", "result": {"results": [{"id": "a", "price_usd": 10.0}]}},
        {
            "tool": "list_categories",
            "result": {"categories": [{"name": "Audio", "price_range_usd": [20.0, 30.0]}]},
        },
        {"tool": "search_catalog", "result": {"results": [{"id": "a", "price_usd": 10.0}]}},
    ]

    assert _cited(log) == ["a"]
    # Prices are evidence occurrences, not a set: a repeated price is harmless.
    assert _prices(log) == [10.0, 20.0, 30.0, 10.0]


def test_retry_delay_reads_the_api_hint_and_caps_it():
    assert _retry_delay("429 ... Please retry in 12.5s.") == 14.5
    assert _retry_delay("RESOURCE_EXHAUSTED") == 65.0
    assert _retry_delay("retry in 3600s") == 120.0
