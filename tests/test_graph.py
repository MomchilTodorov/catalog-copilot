"""The graph topology, without an API key.

`build_graph` takes runners and a router, so these tests substitute both and
check routing, the specialist hand-off, and the reflection loop. The real
providers are exercised by the eval script.
"""

from __future__ import annotations

import pytest

from catalog_copilot.agent import AgentRun, Step
from catalog_copilot.graph import (
    allowed_prices,
    build_graph,
    heuristic_route,
    price_mentions,
    prices_from_run,
    reflect,
    ungrounded_prices,
)


def make_run(
    answer: str,
    ids: tuple[str, ...] = ("sony-wh-1000xm5",),
    price: float = 349.99,
    usage: dict[str, int] | None = None,
):
    results = [
        {"id": product_id, "name": product_id, "price_usd": price} for product_id in ids
    ]
    steps = [Step(tool="search_catalog", args={}, result={"results": results})]
    return AgentRun(answer=answer, steps=steps, messages=[], usage=usage or {})


class FakeRunner:
    def __init__(self, runs: list[AgentRun]):
        self.runs = list(runs)
        self.questions: list[str] = []

    async def run(self, question: str) -> AgentRun:
        self.questions.append(question)
        if len(self.runs) > 1:
            return self.runs.pop(0)
        return self.runs[0]


class FakeRouter:
    def __init__(self, route: str):
        self.route_name = route
        self.seen: list[str] = []

    async def route(self, question: str) -> tuple[str, str]:
        self.seen.append(question)
        return self.route_name, "test"


def test_evidence_prices_include_category_ranges():
    run = AgentRun(
        answer="x",
        steps=[
            Step(
                tool="list_categories",
                args={},
                result={"categories": [{"category": "camera", "price_range_usd": [25.0, 2499.0]}]},
            )
        ],
        messages=[],
    )
    assert prices_from_run(run) == [25.0, 2499.0]


@pytest.mark.parametrize(
    "question,expected",
    [
        ("Compare the Sony XM5 with the Bose QC SE", "compare"),
        ("noise cancelling headphones vs earbuds", "compare"),
        ("What categories do you have?", "browse"),
        ("What kinds of products do you sell?", "browse"),
        ("headphones for flights under 400", "lookup"),
    ],
)
def test_heuristic_routes(question, expected):
    assert heuristic_route(question) == expected


def test_price_parsing_and_grounding():
    assert price_mentions("It costs $1,299.99 or $349.") == [1299.99, 349.0]
    assert ungrounded_prices("Only $349.99.", [349.99]) == []
    assert ungrounded_prices("Actually $399.00.", [349.99]) == [399.0]


def test_a_total_of_two_catalogue_prices_is_grounded():
    assert ungrounded_prices("Together they cost $478.00.", [349.0, 129.0]) == []
    assert ungrounded_prices("The difference is $220.00.", [349.0, 129.0]) == []
    # Arithmetic does not excuse an unrelated number.
    assert ungrounded_prices("Together they cost $479.00.", [349.0, 129.0]) == [479.0]


def test_the_shoppers_budget_is_not_an_invented_price():
    assert set(allowed_prices("headphones under 400 dollars")) == {400.0}
    assert set(allowed_prices("a laptop for less than $1,000")) == {1000.0}
    assert reflect("All under $400.00.", ["sony"], [349.99], "lookup", [400.0]) == ""
    # Without the question's budget, the same sentence fails.
    assert "prices not present" in reflect("All under $400.00.", ["sony"], [349.99], "lookup")


async def test_routes_to_the_chosen_specialist_only():
    runners = {
        route: FakeRunner([make_run(f"answer from {route}")])
        for route in ("lookup", "compare", "browse", "general")
    }
    graph = build_graph(runners, FakeRouter("compare"))

    state = await graph.ainvoke({"question": "which is better?"})

    assert state["route"] == "compare"
    assert state["answer"] == "answer from compare"
    assert runners["compare"].questions == ["which is better?"]
    assert runners["lookup"].questions == []
    assert state["reflection"] == ""


async def test_grounded_answer_is_not_repaired():
    runner = FakeRunner([make_run("The Sony is $349.99.")])
    graph = build_graph({"lookup": runner}, FakeRouter("lookup"))

    state = await graph.ainvoke({"question": "headphones"})

    assert state["reflection"] == ""
    assert len(runner.questions) == 1
    assert not state.get("repaired")


async def test_invented_price_triggers_one_repair():
    runner = FakeRunner(
        [
            make_run("The Sony is $399.00."),
            make_run("The Sony is $349.99."),
        ]
    )
    graph = build_graph({"lookup": runner}, FakeRouter("lookup"))

    state = await graph.ainvoke({"question": "headphones"})

    assert state["repaired"] is True
    assert state["reflection"] == ""
    assert state["answer"] == "The Sony is $349.99."
    assert len(runner.questions) == 2
    assert "prices not present" in runner.questions[1]


async def test_repair_happens_at_most_once():
    bad = make_run("Still $399.00.")
    runner = FakeRunner([bad, bad])
    graph = build_graph({"lookup": runner}, FakeRouter("lookup"))

    state = await graph.ainvoke({"question": "headphones"})

    assert len(runner.questions) == 2
    assert state["repaired"] is True
    assert "prices not present" in state["reflection"]


async def test_usage_is_summed_across_a_repair():
    runner = FakeRunner(
        [
            make_run(
                "The Sony is $399.00.",
                usage={"prompt_tokens": 10, "output_tokens": 2, "total_tokens": 12},
            ),
            make_run(
                "The Sony is $349.99.",
                usage={"prompt_tokens": 20, "output_tokens": 5, "total_tokens": 25},
            ),
        ]
    )
    graph = build_graph({"lookup": runner}, FakeRouter("lookup"))

    state = await graph.ainvoke({"question": "headphones"})

    assert state["usage"] == {
        "prompt_tokens": 30,
        "output_tokens": 7,
        "total_tokens": 37,
    }


async def test_lookup_without_a_citation_is_repaired():
    runner = FakeRunner([make_run("I can help.", ids=()), make_run("The Sony is $349.99.")])
    graph = build_graph({"lookup": runner}, FakeRouter("lookup"))

    state = await graph.ainvoke({"question": "headphones"})

    assert "no product was cited" in runner.questions[1]
    assert state["reflection"] == ""


async def test_browse_is_allowed_to_cite_nothing():
    runner = FakeRunner([make_run("We sell ten categories.", ids=())])
    graph = build_graph({"browse": runner}, FakeRouter("browse"))

    state = await graph.ainvoke({"question": "what do you sell?"})

    assert state["reflection"] == ""
    assert len(runner.questions) == 1


def test_reflect_rejects_empty_answer_and_bad_route_evidence():
    assert reflect("   ", ["sony-wh-1000xm5"], [349.99], "lookup") == "the answer is empty"
    assert reflect("ok", [], [], "lookup") == "no product was cited"
    assert reflect("ok", [], [], "browse") == ""
