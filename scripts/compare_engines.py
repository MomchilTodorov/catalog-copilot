"""Compare the M5 single agent with the M6 graph on the same ten tasks.

Three questions:

1. Does routing put each question on the intended specialist?
2. Does the graph still ground its answers, or does splitting the prompt lose
   evidence?
3. What does the extra layer cost in steps and wall time?

    python scripts/compare_engines.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from catalog_copilot.agent import Agent, get_tool_llm
from catalog_copilot.agent_eval import score_observation, score_run
from catalog_copilot.catalog import load_products
from catalog_copilot.config import Settings
from catalog_copilot.embed import get_embedder
from catalog_copilot.graph import (
    allowed_prices,
    build_catalog_graph,
    prices_from_run,
    ungrounded_prices,
)
from catalog_copilot.index import build_store
from catalog_copilot.retrieve import DenseRetriever
from catalog_copilot.tools import CatalogTools


def summarize(rows: list[dict], engine: str) -> dict:
    passes = sum(1 for row in rows if row["ok"])
    grounded = sum(1 for row in rows if not row["ungrounded"])
    return {
        "engine": engine,
        "tasks": len(rows),
        "pass": passes,
        "grounded": grounded,
        "median_steps": statistics.median(row["steps"] for row in rows),
        "median_seconds": round(statistics.median(row["seconds"] for row in rows), 1),
        "median_tokens": statistics.median(
            row.get("usage", {}).get("total_tokens", 0) for row in rows
        ),
        "total_tokens": sum(
            row.get("usage", {}).get("total_tokens", 0) for row in rows
        ),
        "routes_ok": sum(1 for row in rows if row.get("route_ok")),
        "repairs": sum(1 for row in rows if row.get("repaired")),
    }


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tasks",
        default="data/eval/agent_tasks.json",
        help="Task file; the hard set is data/eval/agent_tasks_hard.json",
    )
    args = parser.parse_args()

    settings = Settings.from_env()
    products_path = ROOT / "data/processed/products.json"
    if not products_path.exists():
        products_path = ROOT / "data/reference/products.json"
    products = load_products(products_path)
    tasks_path = Path(args.tasks)
    if not tasks_path.is_absolute():
        tasks_path = ROOT / tasks_path
    tasks = json.loads(tasks_path.read_text(encoding="utf-8"))

    embedder = get_embedder(settings)
    store = await build_store(products, embedder)
    tools = CatalogTools(DenseRetriever(store, embedder), products)

    agent = Agent(get_tool_llm(settings), tools, max_steps=6)
    graph = build_catalog_graph(settings, tools, max_steps=6)

    agent_rows: list[dict] = []
    graph_rows: list[dict] = []

    print("Single agent")
    for task in tasks:
        started = time.perf_counter()
        run = await agent.run(task["question"])
        elapsed = time.perf_counter() - started
        result = score_run(task, run)
        prices = prices_from_run(run)
        allowed = allowed_prices(task["question"])
        bad = ungrounded_prices(run.answer, [*prices, *allowed])
        agent_rows.append(
            {
                "id": task["id"],
                "ok": result.ok,
                "steps": result.steps,
                "ungrounded": bad,
                "answer": run.answer,
                "prices": prices,
                "allowed": allowed,
                "cited": run.cited_ids,
                "seconds": elapsed,
                "usage": run.usage,
            }
        )
        print(f"  {'PASS' if result.ok else 'FAIL'}  {task['id']:<34} {elapsed:5.1f}s")

    print("\nGraph")
    for task in tasks:
        started = time.perf_counter()
        state = await graph.ainvoke({"question": task["question"]})
        elapsed = time.perf_counter() - started
        result = score_observation(
            task,
            answer=state.get("answer", ""),
            cited=state.get("cited", []),
            tools_used=state.get("tools", []),
            steps=state.get("steps", 0),
        )
        bad = ungrounded_prices(
            state.get("answer", ""),
            [*state.get("prices", []), *allowed_prices(task["question"])],
        )
        route_ok = state.get("route") == task.get("expect_route")
        graph_rows.append(
            {
                "id": task["id"],
                "ok": result.ok,
                "steps": result.steps,
                "ungrounded": bad,
                "answer": state.get("answer", ""),
                "cited": state.get("cited", []),
                "seconds": elapsed,
                "route": state.get("route"),
                "route_ok": route_ok,
                "repaired": bool(state.get("repaired")),
                "reflection": state.get("reflection", ""),
                "first_reflection": state.get("first_reflection", ""),
                "usage": state.get("usage", {}),
            }
        )
        print(
            f"  {'PASS' if result.ok else 'FAIL'}  {task['id']:<34} "
            f"{elapsed:5.1f}s  route={state.get('route')}"
            + ("" if route_ok else f" (expected {task.get('expect_route')})")
        )

    agent_summary = summarize(agent_rows, "agent")
    graph_summary = summarize(graph_rows, "graph")

    print("\nengine  pass      grounded  routes  repairs  median steps  median tokens  median s")
    print("-" * 86)
    for summary in (agent_summary, graph_summary):
        print(
            f"{summary['engine']:<8}{summary['pass']:>2}/{summary['tasks']}   "
            f"{summary['grounded']:>2}/{summary['tasks']}     "
            f"{summary['routes_ok']:>2}/{summary['tasks']}   "
            f"{summary['repairs']:>2}       "
            f"{summary['median_steps']:>4}          "
            f"{summary['median_tokens']:>7.0f}       "
            f"{summary['median_seconds']:>5}"
        )

    out = ROOT / "data/processed" / (
        "compare_engines_hard.json"
        if tasks_path.stem.endswith("hard")
        else "compare_engines.json"
    )
    out.write_text(
        json.dumps({"agent": agent_rows, "graph": graph_rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nDetails -> {out}")

    failures = [row for row in graph_rows if not row["ok"] or row["ungrounded"]]
    if failures:
        print("\nGraph failures / ungrounded answers:")
        for row in failures:
            print(f"  {row['id']}: {row['ungrounded'] or row['reflection']}")
    return 0 if graph_summary["pass"] == len(tasks) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
