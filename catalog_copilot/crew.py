"""CrewAI port of the catalogue assistant, for the M7 comparison.

Two agents, one task each:

    researcher (tools) -> writer (no tools)

CrewAI owns the loop, the tool calling and the hand-off between agents. Our
`CatalogTools` handlers are wrapped as sync tools because CrewAI tools are sync;
the eval runs the whole crew in a worker thread so `asyncio.run` inside a tool
has no running loop to collide with.

The point of this module is not that it is shorter. It is to answer three
questions with measurements: does a second agent improve grounding, what does
the framework cost per question, and how much of the control flow disappears
into configuration.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any

from crewai import LLM, Agent, Crew, Process, Task
from crewai.tools import tool

from .config import Settings
from .graph import cited_from_result, prices_from_result
from .tools import CatalogTools


def _json(result: Any) -> str:
    return json.dumps(result, ensure_ascii=False)


def make_tools(tools: CatalogTools, log: list[dict[str, Any]]) -> list[Any]:
    """Wrap the shared handlers. `log` is the evidence trail used by the eval."""

    def record(name: str, result: Any) -> str:
        log.append({"tool": name, "result": result})
        return _json(result)

    @tool("search_catalog")
    def search_catalog(
        query: str, category: str = "", max_price: float = 0.0, k: int = 5
    ) -> str:
        """Semantic search over the product catalogue. Use this first for any
        shopping request. Returns product ids, names, categories, prices and a
        one-line summary, best match first. `category` may be empty; `max_price`
        may be 0 for no limit."""
        args: dict[str, Any] = {"query": query, "k": k}
        if category.strip():
            args["category"] = category.strip()
        if max_price and max_price > 0:
            args["max_price"] = max_price
        return record("search_catalog", asyncio.run(tools.call("search_catalog", args)))

    @tool("get_product")
    def get_product(product_id: str) -> str:
        """Fetch the full record for one product by id: features, attributes and
        use cases. Use after search_catalog when the shopper asks for detail."""
        return record(
            "get_product",
            asyncio.run(tools.call("get_product", {"product_id": product_id})),
        )

    @tool("compare_products")
    def compare_products(product_ids: list[str]) -> str:
        """Compare two to four products side by side on their attributes, price
        and features. Use when the shopper asks which of several options is
        better."""
        return record(
            "compare_products",
            asyncio.run(tools.call("compare_products", {"product_ids": product_ids})),
        )

    @tool("list_categories")
    def list_categories() -> str:
        """List the catalogue's categories with product counts and price ranges.
        Use when the request is vague or when you need a valid category value."""
        return record("list_categories", asyncio.run(tools.call("list_categories", {})))

    return [search_catalog, get_product, compare_products, list_categories]


def build_crew(
    settings: Settings,
    tools: CatalogTools,
    question: str,
    log: list[dict[str, Any]],
) -> Crew:
    llm = LLM(
        model=f"gemini/{settings.llm_model}",
        api_key=settings.api_key,
        temperature=0.2,
    )

    researcher = Agent(
        role="Catalogue researcher",
        goal=(
            "Find the products that match the shopper's request, using only the "
            "catalogue tools, and return their ids, names, prices and relevant specs."
        ),
        backstory=(
            "You are meticulous about evidence. You call tools before you speak and "
            "never invent a product, price or specification."
        ),
        tools=make_tools(tools, log),
        llm=llm,
        allow_delegation=False,
        max_iter=5,
        verbose=False,
    )

    writer = Agent(
        role="Recommendation writer",
        goal=(
            "Turn the researcher's findings into a concise shopping answer: at most "
            "three products, each with a price and one reason."
        ),
        backstory=(
            "You are a clear, honest writer. You use only the evidence in front of "
            "you and say so plainly when nothing suitable was found."
        ),
        tools=[],
        llm=llm,
        allow_delegation=False,
        max_iter=2,
        verbose=False,
    )

    research = Task(
        description=(
            f"Shopper question: {question}\n\n"
            "Search the catalogue and gather evidence. If the shopper compares "
            "named products, search for them and call compare_products. If the "
            "question is about what the shop sells, call list_categories. Return "
            "the ids, names, prices and the one or two specs that matter."
        ),
        expected_output=(
            "A compact list of matching products with ids, names, USD prices and "
            "the relevant specs, or a statement that nothing matched."
        ),
        agent=researcher,
    )

    write = Task(
        description=(
            f"Shopper question: {question}\n\n"
            "Write the final answer for the shopper using only the researcher's "
            "findings. Recommend at most three products with name, price and one "
            "reason each. Do not invent a product or a price. Keep it short. If "
            "there is no suitable product, say so and suggest a broader request."
        ),
        expected_output="A short, grounded shopping answer in Markdown.",
        agent=writer,
        context=[research],
    )

    return Crew(
        agents=[researcher, writer],
        tasks=[research, write],
        process=Process.sequential,
        verbose=False,
        memory=False,
        tracing=False,
    )


def run_crew(settings: Settings, tools: CatalogTools, question: str) -> dict[str, Any]:
    """Run synchronously; call via `asyncio.to_thread` from async code."""
    log: list[dict[str, Any]] = []
    crew = build_crew(settings, tools, question, log)
    output = crew.kickoff()
    answer = getattr(output, "raw", None) or str(output)
    tasks_output = list(getattr(output, "tasks_output", []) or [])
    usage = getattr(output, "token_usage", None)
    return {
        "answer": answer,
        "research": tasks_output[0].raw if tasks_output else "",
        "log": log,
        "tools": [entry["tool"] for entry in log],
        "cited": _cited(log),
        "prices": _prices(log),
        "tokens": int(getattr(usage, "total_tokens", 0) or 0),
        "requests": int(getattr(usage, "successful_requests", 0) or 0),
    }


def _retry_delay(text: str) -> float:
    match = re.search(r"retry in ([\d.]+)s", text) or re.search(
        r"retryDelay'?:?\s*'?(\d+)s", text
    )
    return min(float(match.group(1)) + 2 if match else 65.0, 120.0)


def run_crew_with_retry(
    settings: Settings,
    tools: CatalogTools,
    question: str,
    attempts: int = 4,
) -> dict[str, Any]:
    """CrewAI's native Gemini client retries briefly; the free tier needs longer.

    A 429 in the middle of a crew loses the whole run, so the task is replayed
    after the delay the API asks for. The tools are read-only, so replay is safe.
    """
    for attempt in range(attempts):
        try:
            return run_crew(settings, tools, question)
        except Exception as exc:
            text = str(exc)
            retryable = "429" in text or "503" in text or "UNAVAILABLE" in text
            if not retryable or attempt == attempts - 1:
                raise
            delay = _retry_delay(text)
            print(f"  rate limited; sleeping {delay:.0f}s before retry")
            time.sleep(delay)
    raise RuntimeError("unreachable")


def _cited(log: list[dict[str, Any]]) -> list[str]:
    seen: list[str] = []
    for entry in log:
        for product_id in cited_from_result(entry["result"]):
            if product_id not in seen:
                seen.append(product_id)
    return seen


def _prices(log: list[dict[str, Any]]) -> list[float]:
    return [price for entry in log for price in prices_from_result(entry["result"])]
