"""LangGraph orchestration: a router and four specialists.

The M5 agent is one loop with four tools. Here the same tools are split across
specialists, and a router decides which specialist sees the question:

    question -> route -> lookup | compare | browse | general -> reflect -> END
                              ^                     |
                              +------- repair ------+   (one retry)

Why a graph instead of one bigger prompt?

- **A smaller tool surface per route.** The compare specialist cannot call
  `get_product`; the browse specialist cannot call `search_catalog`. Fewer
  choices make wrong choices rarer.
- **An explicit state.** Route, evidence, answer and reflection are inspectable
  between steps, which is exactly what the M5 loop hid inside a message list.
- **A place for quality control.** `reflect` is a deterministic check, not
  another model opinion: empty answers, missing citations and invented prices
  are cheap to detect and worth one retry.

The graph is deliberately test-friendly: `build_graph` takes runners and a
router, so tests exercise the topology without an API key.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph

from .agent import SYSTEM, Agent, AgentRun, add_usage, get_tool_llm, report_progress
from .config import Settings
from .llm import JsonLLM, LLMError, get_llm
from .tools import CatalogTools

ROUTES = ("lookup", "compare", "browse", "general")

COMPARE_HINTS = ("compare", " vs ", "versus", "difference between", "which is better")
BROWSE_HINTS = (
    "what categories",
    "what kinds",
    "what do you sell",
    "what do you have",
    "what products",
)

ROUTE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "route": {"type": "string", "enum": list(ROUTES)},
        "reason": {"type": "string"},
    },
    "required": ["route"],
}

ROUTE_PROMPT = """Route a shopping question to one specialist.

- lookup: one product or one search ("noise cancelling headphones under 400")
- compare: the shopper explicitly compares two or more named products
- browse: asks what the catalogue contains, or is too vague to search
- general: needs several searches or advice beyond a single lookup

Return JSON with `route` and a one-sentence `reason`.

QUESTION: {question}"""

PROMPTS = {
    "lookup": """You are the lookup specialist for a 103-product catalogue.
Use `search_catalog` first. Use `get_product` only when the shopper asks for
detail. Recommend at most three products with name, price and one reason each.
Never invent a product or price; only cite what a tool returned.""",
    "compare": """You are the comparison specialist for a 103-product catalogue.
Find the named products with `search_catalog`, then call `compare_products` with
their ids. Explain the trade-off in two or three sentences and name a winner for
the stated use case. Never invent a specification.""",
    "browse": """You are the catalogue guide. Use `list_categories` to answer
questions about what the shop sells. Give counts and price ranges. Do not
recommend specific products unless the shopper asks for one.""",
    "general": SYSTEM,
}

TOOLSETS: dict[str, list[str] | None] = {
    "lookup": ["search_catalog", "get_product"],
    "compare": ["search_catalog", "compare_products"],
    "browse": ["list_categories"],
    "general": None,
}

PRICE_RE = re.compile(r"\$\s*([\d,]+(?:\.\d{1,2})?)")
BUDGET_RE = re.compile(
    r"\b(?:under|below|less than|up to|max(?:imum)?|around|about)\s*\$?\s*"
    r"([\d,]+(?:\.\d{1,2})?)",
    re.I,
)


class Runner(Protocol):
    async def run(self, question: str) -> AgentRun: ...


class Router(Protocol):
    async def route(self, question: str) -> tuple[str, str]: ...


class GraphState(TypedDict, total=False):
    question: str
    route: str
    reason: str
    answer: str
    cited: list[str]
    prices: list[float]
    tools: list[str]
    steps: int
    usage: dict[str, int]
    reflection: str
    first_reflection: str
    repaired: bool


def heuristic_route(question: str) -> str:
    lowered = f" {question.lower()} "
    if any(hint in lowered for hint in COMPARE_HINTS):
        return "compare"
    if any(hint in lowered for hint in BROWSE_HINTS):
        return "browse"
    return "lookup"


class LLMRouter:
    """One cheap JSON call, with a deterministic fallback when it fails."""

    def __init__(self, llm: JsonLLM | None = None):
        self.llm = llm

    async def route(self, question: str) -> tuple[str, str]:
        if self.llm is None:
            return heuristic_route(question), "heuristic (no model)"
        try:
            data = await self.llm.complete_json(
                system="You route questions. Return only JSON.",
                prompt=ROUTE_PROMPT.format(question=question),
                schema=ROUTE_SCHEMA,
                temperature=0.0,
            )
            route = data.get("route")
            if route in ROUTES:
                return route, str(data.get("reason", ""))
        except LLMError:
            pass
        return heuristic_route(question), "fallback after routing error"


def price_mentions(text: str) -> list[float]:
    return [float(match.replace(",", "")) for match in PRICE_RE.findall(text)]


def allowed_prices(question: str) -> list[float]:
    """Amounts the shopper stated themselves.

    "Under $400" in the answer is a budget, not a product price, and flagging it
    as invented would make the check noisy. The question owns those numbers.
    """
    amounts = [float(match.replace(",", "")) for match in PRICE_RE.findall(question)]
    amounts += [float(match.replace(",", "")) for match in BUDGET_RE.findall(question)]
    return amounts


def ungrounded_prices(answer: str, evidence: list[float]) -> list[float]:
    """Prices in the answer that are neither evidence nor simple arithmetic.

    A shopper-facing answer often adds two catalogue prices to show a combined
    total. Treating that sum as invented made the checker flag a correct answer,
    so exact pairwise sums and differences are allowed. This is deliberately
    narrow: it does not bless arbitrary arithmetic, and a three-item total still
    needs to be checked by a human.
    """
    values = [round(price, 2) for price in evidence]
    known = set(values)
    for index, first in enumerate(values):
        for second in values[index + 1 :]:
            known.add(round(first + second, 2))
            known.add(round(abs(first - second), 2))
    return [price for price in price_mentions(answer) if round(price, 2) not in known]


def result_items(result: Any) -> Iterator[dict[str, Any]]:
    """Yield the product-like dicts inside any tool result."""
    if not isinstance(result, dict):
        return
    for key in ("results", "products", "categories"):
        for item in result.get(key, []) or []:
            if isinstance(item, dict):
                yield item


def cited_from_result(result: Any) -> list[str]:
    ids: list[str] = []
    for item in result_items(result):
        product_id = item.get("id")
        if product_id and product_id not in ids:
            ids.append(product_id)
    return ids


def prices_from_result(result: Any) -> list[float]:
    prices: list[float] = []
    for item in result_items(result):
        price = item.get("price_usd")
        if isinstance(price, (int, float)):
            prices.append(float(price))
        # list_categories returns a [min, max] range, not one price.
        for bound in item.get("price_range_usd", []) or []:
            if isinstance(bound, (int, float)):
                prices.append(float(bound))
    return prices


def prices_from_run(run: AgentRun) -> list[float]:
    return [price for step in run.steps for price in prices_from_result(step.result)]


def _state_from_run(run: AgentRun) -> GraphState:
    return {
        "answer": run.answer,
        "cited": run.cited_ids,
        "prices": prices_from_run(run),
        "tools": [step.tool for step in run.steps],
        "steps": len(run.steps),
        "usage": dict(run.usage),
    }


def reflect(
    answer: str,
    cited: list[str],
    prices: list[float],
    route: str,
    allowed: list[float] | None = None,
) -> str:
    """Deterministic quality check. Returns a problem string, or ''."""
    problems: list[str] = []
    if not answer.strip():
        problems.append("the answer is empty")
    if route in ("lookup", "compare") and not cited:
        problems.append("no product was cited")
    invented = ungrounded_prices(answer, [*prices, *(allowed or [])])
    if invented:
        shown = ", ".join(f"${price:,.2f}" for price in invented)
        problems.append(f"prices not present in tool results: {shown}")
    return "; ".join(problems)


def build_graph(runners: dict[str, Runner], router: Router):
    async def route_node(state: GraphState) -> GraphState:
        report_progress("Choosing a workflow with Gemini…")
        route, reason = await router.route(state["question"])
        return {"route": route, "reason": reason}

    def specialist(route: str):
        async def node(state: GraphState) -> GraphState:
            run = await runners[route].run(state["question"])
            return _state_from_run(run)

        return node

    async def reflect_node(state: GraphState) -> GraphState:
        report_progress("Checking the answer against the catalogue…")
        problem = reflect(
            state.get("answer", ""),
            state.get("cited", []),
            state.get("prices", []),
            state.get("route", "lookup"),
            allowed_prices(state.get("question", "")),
        )
        return {"reflection": problem}

    async def repair_node(state: GraphState) -> GraphState:
        correction = (
            f"\n\nYour previous answer had a problem: {state['reflection']}. "
            "Answer again, using only tool results. Do not mention a price the "
            "tools did not return."
        )
        run = await runners[state["route"]].run(state["question"] + correction)
        updated = _state_from_run(run)
        updated["usage"] = add_usage(dict(state.get("usage", {})), run.usage)
        updated["repaired"] = True
        updated["first_reflection"] = state["reflection"]
        updated["reflection"] = reflect(
            updated.get("answer", ""),
            updated.get("cited", []),
            updated.get("prices", []),
            state["route"],
            allowed_prices(state.get("question", "")),
        )
        return updated

    def after_reflect(state: GraphState) -> str:
        if state.get("reflection") and not state.get("repaired"):
            return "repair"
        return "finalize"

    builder = StateGraph(GraphState)
    builder.add_node("route", route_node)
    for route in ROUTES:
        builder.add_node(route, specialist(route))
    builder.add_node("reflect", reflect_node)
    builder.add_node("repair", repair_node)

    builder.add_edge(START, "route")
    builder.add_conditional_edges(
        "route", lambda state: state["route"], {route: route for route in ROUTES}
    )
    for route in ROUTES:
        builder.add_edge(route, "reflect")
    builder.add_conditional_edges(
        "reflect", after_reflect, {"repair": "repair", "finalize": END}
    )
    builder.add_edge("repair", END)
    return builder.compile()


def build_catalog_graph(settings: Settings, tools: CatalogTools, max_steps: int = 6):
    llm = get_tool_llm(settings)
    router = LLMRouter(get_llm(settings))
    runners: dict[str, Runner] = {
        route: Agent(
            llm,
            tools,
            max_steps,
            system=PROMPTS[route],
            tool_names=TOOLSETS[route],
        )
        for route in ROUTES
    }
    return build_graph(runners, router)
