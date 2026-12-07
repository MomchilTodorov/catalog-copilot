"""Offline end-to-end checks behind `catalog verify`.

The unit tests pin each stage. This module checks that the stages still fit
together with no API key and no model: committed data -> validated products ->
index -> retrieval -> tools -> agent loop -> MCP subprocess -> Gradio app.

Every check returns a row instead of raising, so one broken stage produces a
readable report rather than hiding the rest. The command exits non-zero if any
row fails, which makes it usable in CI.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Awaitable, Callable

from .agent import Agent, AssistantTurn, ScriptedToolLLM, ToolCall
from .catalog import load_products
from .config import ROOT, Settings
from .embed import HashingEmbedder
from .evaluate import load_queries
from .extract import heuristic_extract
from .index import build_store
from .retrieve import DenseRetriever
from .schemas import RawListing
from .tools import CatalogTools

RETRIEVAL_CASES = [
    ("Sony WH-1000XM5", "sony-wh-1000xm5"),
    ("Bose QuietComfort SE", "bose-quietcomfort-se"),
    ("Dell UltraSharp 27", "dell-ultrasharp-u2723qe"),
    ("coffee grinder under 500", "fellow-ode-brew-grinder-gen-2"),
]
TOOL_NAMES = {"search_catalog", "get_product", "compare_products", "list_categories"}
ROUTES = {"lookup", "compare", "browse", "general"}


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    seconds: float


def _clip(text: str, limit: int = 180) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


async def _measure(
    checks: list[Check], name: str, run: Callable[[], Awaitable[str]]
) -> bool:
    started = time.perf_counter()
    try:
        detail = await run()
        ok = True
    except Exception as exc:  # a failed check is data, not a crash
        detail = f"{type(exc).__name__}: {exc}"
        ok = False
    checks.append(Check(name, ok, _clip(detail), time.perf_counter() - started))
    return ok


async def run_checks(
    products_path: Path | None = None,
    *,
    include_mcp: bool = True,
    include_app: bool = True,
) -> list[Check]:
    path = Path(products_path) if products_path else ROOT / "data/reference/products.json"
    checks: list[Check] = []

    try:
        products = load_products(path)
    except Exception as exc:
        return [Check("data.products", False, _clip(f"{type(exc).__name__}: {exc}"), 0.0)]

    def data_products() -> str:
        ids = {p.id for p in products}
        categories = {p.category.value for p in products}
        assert len(products) >= 100, f"only {len(products)} products"
        assert len(ids) == len(products), "duplicate product ids"
        assert len(categories) >= 8, f"only {len(categories)} categories"
        return f"{len(products)} products, {len(categories)} categories, unique ids"

    async def data_queries() -> str:
        queries = load_queries(ROOT / "data/eval/queries.json")
        sources = {p.source_id for p in products}
        missing = sorted({s for query in queries for s in query.expected if s not in sources})
        assert len(queries) >= 50, f"only {len(queries)} queries"
        assert not missing, f"gold source ids missing from catalogue: {missing[:3]}"
        return f"{len(queries)} queries, all gold source ids exist"

    async def data_tasks() -> str:
        task_files = sorted((ROOT / "data/eval").glob("agent_tasks*.json"))
        assert task_files, "no agent task files"
        product_ids = {p.id for p in products}
        total = 0
        for task_file in task_files:
            payload = json.loads(task_file.read_text(encoding="utf-8"))
            total += len(payload)
            for task in payload:
                unknown = set(task.get("must_call", [])) - TOOL_NAMES
                assert not unknown, f"{task['id']} needs unknown tools: {unknown}"
                expected = [
                    *task.get("expect_any", []),
                    *task.get("expect_all", []),
                    *(pid for group in task.get("expect_groups", []) for pid in group),
                ]
                bad_ids = set(expected) - product_ids
                assert not bad_ids, f"{task['id']} expects unknown ids: {bad_ids}"
                if task.get("expect_groups"):
                    assert all(task["expect_groups"]), f"{task['id']} has an empty group"
                if task.get("expect_route"):
                    assert task["expect_route"] in ROUTES, f"{task['id']} has a bad route"
        return f"{total} agent tasks across {len(task_files)} files; tools and ids valid"

    async def extract_offline() -> str:
        raw = json.loads(
            (ROOT / "data/raw/products.json").read_text(encoding="utf-8")
        )
        assert raw, "no raw listings"
        for item in raw:
            heuristic_extract(RawListing.model_validate(item))
        return f"{len(raw)}/{len(raw)} listings -> a valid Product"

    embedder = HashingEmbedder()
    try:
        store = await build_store(products, embedder)
        index_error: str | None = None
    except Exception as exc:
        store = None
        index_error = f"{type(exc).__name__}: {exc}"

    async def index_offline() -> str:
        if store is None:
            raise RuntimeError(index_error)
        assert len(store) == len(products), f"{len(store)} records for {len(products)} products"
        assert embedder.dim > 0
        return f"{len(store)} records, dim {embedder.dim}"

    retriever = DenseRetriever(store, embedder) if store is not None else None

    async def retrieval_dense() -> str:
        if retriever is None:
            raise RuntimeError(index_error)
        for query, expected in RETRIEVAL_CASES:
            hits = await retriever.search(query, k=5)
            found = [hit.record.id for hit in hits]
            assert expected in found, f"{query!r} missed {expected}: {found}"
        filtered = await retriever.search("headphones", k=5, max_price=250)
        assert filtered, "price filter returned nothing"
        assert all(hit.record.metadata["price_usd"] <= 250 for hit in filtered)
        return f"{len(RETRIEVAL_CASES)}/{len(RETRIEVAL_CASES)} probes in top 5; filter holds"

    tools = CatalogTools(retriever, products) if retriever is not None else None

    async def tools_surface() -> str:
        if tools is None:
            raise RuntimeError(index_error)
        search = await tools.call("search_catalog", {"query": "Sony WH-1000XM5", "k": 2})
        assert len(search["results"]) == 2
        detail = await tools.call("get_product", {"product_id": "sony-wh-1000xm5"})
        assert detail["brand"] == "Sony"
        comparison = await tools.call(
            "compare_products",
            {"product_ids": ["sony-wh-1000xm5", "bose-quietcomfort-se"]},
        )
        assert len(comparison["products"]) == 2
        categories = await tools.call("list_categories", {})
        assert len(categories["categories"]) == len({p.category.value for p in products})
        missing = await tools.call("get_product", {"product_id": "ghost"})
        assert "error" in missing and "hint" in missing
        return "4/4 tools; unknown id returns an error value"

    async def agent_scripted() -> str:
        if tools is None:
            raise RuntimeError(index_error)
        llm = ScriptedToolLLM(
            [
                AssistantTurn(
                    tool_calls=[
                        ToolCall(name="search_catalog", args={"query": "Sony WH-1000XM5", "k": 3})
                    ]
                ),
                AssistantTurn(text="The Sony WH-1000XM5 costs $349.99 and matches the request."),
            ]
        )
        run = await Agent(llm, tools, max_steps=3).run("Which Sony headphones do you have?")
        assert [step.tool for step in run.steps] == ["search_catalog"]
        assert "sony-wh-1000xm5" in run.cited_ids
        assert not run.truncated
        assert "$349.99" in run.answer
        return f"search -> answer, {len(run.steps)} step, cited {len(run.cited_ids)} id"

    await _measure(checks, "data.products", lambda: _sync(data_products))
    await _measure(checks, "data.queries", data_queries)
    await _measure(checks, "data.tasks", data_tasks)
    await _measure(checks, "extract.offline", extract_offline)
    await _measure(checks, "index.offline", index_offline)
    await _measure(checks, "retrieval.dense", retrieval_dense)
    await _measure(checks, "tools.surface", tools_surface)
    await _measure(checks, "agent.scripted", agent_scripted)

    if include_mcp:
        async def mcp_stdio() -> str:
            from .mcp_client import call_tool, list_tools, stdio_session

            async with stdio_session(
                args=[
                    "-m",
                    "catalog_copilot.mcp_server",
                    "--products",
                    str(path.resolve()),
                ],
                env={"CATALOG_OFFLINE": "1"},
                quiet=True,
            ) as session:
                listed = await list_tools(session)
                assert {tool.name for tool in listed} == TOOL_NAMES
                result = await call_tool(
                    session, "get_product", {"product_id": "sony-wh-1000xm5"}
                )
                assert not result.isError
                assert result.structuredContent["brand"] == "Sony"
            return "4 tools listed; get_product round trip"

        await _measure(checks, "mcp.stdio", mcp_stdio)

    if include_app:
        async def app_build() -> str:
            from .app import build_app

            local = replace(Settings.from_env(), offline=True, api_key=None)
            demo = build_app(store, embedder, local, products)
            assert len(demo.blocks) > 0
            return f"Blocks built offline ({len(demo.blocks)} components)"

        await _measure(checks, "app.build", app_build)

    return checks


async def _sync(fn: Callable[[], str]) -> str:
    return fn()


def format_report(checks: list[Check]) -> str:
    width = max((len(check.name) for check in checks), default=0)
    lines = []
    for check in checks:
        status = "PASS" if check.ok else "FAIL"
        lines.append(
            f"{status}  {check.name:<{width}}  {check.detail}  "
            f"({check.seconds * 1000:.0f} ms)"
        )
    passed = sum(1 for check in checks if check.ok)
    total = sum(check.seconds for check in checks)
    lines.append("")
    lines.append(f"{passed}/{len(checks)} checks passed in {total:.2f} s")
    return "\n".join(lines)
