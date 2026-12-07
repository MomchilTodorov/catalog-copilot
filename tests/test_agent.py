"""The loop, its two failure modes, and the Gemini translation.

No network: `ScriptedToolLLM` replays turns, which is exactly what makes the
loop testable. The Gemini payload test guards the 400-shaped trap: Gemini has no
"tool" role, so a function response must be a *user* turn.
"""

from __future__ import annotations

import pytest

from catalog_copilot.agent import (
    Agent,
    AssistantTurn,
    ScriptedToolLLM,
    ToolCall,
    format_trace,
    to_gemini_contents,
)
from catalog_copilot.schemas import Product
from catalog_copilot.store import Hit, product_record
from catalog_copilot.tools import CatalogTools


class FakeRetriever:
    def __init__(self, products: list[Product]):
        self.products = products

    async def search(self, query, k=5, *, category=None, max_price=None, vector=None):
        return [Hit(product_record(p), 0.9) for p in self.products[:k]]


@pytest.fixture
def products(product_dict) -> list[Product]:
    return [Product.model_validate(product_dict)]


@pytest.fixture
def tools(products) -> CatalogTools:
    return CatalogTools(FakeRetriever(products), products)


async def test_search_then_answer_records_every_step(tools):
    llm = ScriptedToolLLM(
        [
            AssistantTurn(
                tool_calls=[ToolCall("search_catalog", {"query": "noise cancelling headphones"})]
            ),
            AssistantTurn(text="The Sony WH-1000XM5 at $349.99 is the pick."),
        ]
    )
    run = await Agent(llm, tools).run("good headphones for flights?")

    assert run.answer.startswith("The Sony")
    assert not run.truncated
    assert [s.tool for s in run.steps] == ["search_catalog"]
    assert run.steps[0].result["results"][0]["id"] == "sony-wh-1000xm5"
    assert run.cited_ids == ["sony-wh-1000xm5"]


async def test_tool_errors_go_back_to_the_model_so_it_can_recover(tools):
    llm = ScriptedToolLLM(
        [
            AssistantTurn(tool_calls=[ToolCall("get_product", {"product_id": "ghost"})]),
            AssistantTurn(tool_calls=[ToolCall("search_catalog", {"query": "headphones"})]),
            AssistantTurn(text="Found it."),
        ]
    )
    run = await Agent(llm, tools).run("tell me about the ghost")

    assert "error" in run.steps[0].result
    assert run.steps[1].tool == "search_catalog"
    # The model saw the error as a tool message, not an exception.
    tool_messages = [m for m in run.messages if m["role"] == "tool"]
    assert tool_messages[0]["name"] == "get_product"
    assert "error" in tool_messages[0]["result"]
    assert run.answer == "Found it."


async def test_routes_restrict_the_tool_surface(tools):
    llm = ScriptedToolLLM(
        [
            AssistantTurn(tool_calls=[ToolCall("list_categories", {})]),
            AssistantTurn(text="Done."),
        ]
    )
    agent = Agent(llm, tools, tool_names=["search_catalog"], system="route prompt")
    run = await agent.run("headphones")

    assert llm.seen_tools[0] == ["search_catalog"]
    assert llm.seen_system[0] == "route prompt"
    assert run.steps[0].result["error"].startswith("tool 'list_categories' is not available")
    assert run.steps[0].result["available_tools"] == ["search_catalog"]


async def test_step_limit_stops_a_loop_and_says_so(tools):
    looping = ScriptedToolLLM(
        [AssistantTurn(tool_calls=[ToolCall("list_categories", {})])]
    )
    run = await Agent(looping, tools, max_steps=3).run("keep going")

    assert run.truncated
    assert len(run.steps) == 3
    assert "3 tool steps" in run.answer


async def test_no_tool_call_at_all_still_answers(tools):
    llm = ScriptedToolLLM([AssistantTurn(text="I need a budget first.")])
    run = await Agent(llm, tools).run("something")
    assert run.answer == "I need a budget first."
    assert run.steps == []


async def test_usage_is_summed_across_turns(tools):
    llm = ScriptedToolLLM(
        [
            AssistantTurn(
                tool_calls=[ToolCall("list_categories", {})],
                usage={"prompt_tokens": 10, "output_tokens": 2, "total_tokens": 12},
            ),
            AssistantTurn(
                text="Done.",
                usage={"prompt_tokens": 20, "output_tokens": 5, "total_tokens": 25},
            ),
        ]
    )
    run = await Agent(llm, tools).run("what do you sell?")

    assert run.usage == {
        "prompt_tokens": 30,
        "output_tokens": 7,
        "total_tokens": 37,
    }


def test_gemini_translation_uses_user_role_for_function_responses():
    messages = [
        {"role": "user", "text": "find headphones"},
        {
            "role": "assistant",
            "text": None,
            "tool_calls": [ToolCall("search_catalog", {"query": "headphones"})],
        },
        {"role": "tool", "name": "search_catalog", "result": {"results": []}},
        {"role": "assistant", "text": "Nothing matched."},
    ]
    contents = to_gemini_contents(messages)

    assert [c["role"] for c in contents] == ["user", "model", "user", "model"]
    assert contents[1]["parts"][0]["functionCall"]["name"] == "search_catalog"
    assert contents[2]["parts"][0]["functionResponse"]["name"] == "search_catalog"
    assert contents[2]["parts"][0]["functionResponse"]["response"] == {"result": {"results": []}}


def test_gemini_translation_echoes_thought_signature():
    messages = [
        {"role": "user", "text": "find headphones"},
        {
            "role": "assistant",
            "text": None,
            "tool_calls": [
                ToolCall("search_catalog", {"query": "headphones"}, thought_signature="sig-123")
            ],
        },
        {"role": "tool", "name": "search_catalog", "result": {"results": []}},
    ]
    contents = to_gemini_contents(messages)
    call_part = contents[1]["parts"][0]
    assert call_part["thoughtSignature"] == "sig-123"
    assert call_part["functionCall"]["name"] == "search_catalog"


def test_trace_is_readable_and_bounded(tools):
    from catalog_copilot.agent import AgentRun, Step

    run = AgentRun(
        answer="x",
        steps=[Step(tool="search_catalog", args={"query": "a" * 300}, result={"results": ["b" * 300]})],
        messages=[],
    )
    trace = format_trace(run)
    assert trace.startswith("1. search_catalog(")
    assert "…" in trace
    assert len(trace) < 520
    assert format_trace(AgentRun(answer="x", steps=[], messages=[])) == "(no tool calls)"
