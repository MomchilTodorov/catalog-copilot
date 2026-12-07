"""Run an engine over a fixed task list and score what it actually did.

Ten questions, ten declared expectations. This is the agent equivalent of the
retrieval eval: it costs a handful of API calls and turns "the demo worked" into
a number with a failure list.

    python scripts/eval_agent.py
    python scripts/eval_agent.py --tasks data/eval/agent_tasks_hard.json --engine graph
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from catalog_copilot.agent import Agent, format_trace, get_tool_llm
from catalog_copilot.agent_eval import format_agent_report, score_observation, score_run
from catalog_copilot.catalog import load_products
from catalog_copilot.config import Settings
from catalog_copilot.embed import get_embedder
from catalog_copilot.graph import build_catalog_graph
from catalog_copilot.index import build_store
from catalog_copilot.retrieve import DenseRetriever
from catalog_copilot.tools import CatalogTools


def _task_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tasks",
        default="data/eval/agent_tasks.json",
        help="Task file; the hard set is data/eval/agent_tasks_hard.json",
    )
    parser.add_argument("--engine", choices=("agent", "graph"), default="agent")
    parser.add_argument("--out", default=None, help="Where to write the JSON record")
    args = parser.parse_args()

    settings = Settings.from_env()
    products_path = ROOT / "data/processed/products.json"
    if not products_path.exists():
        products_path = ROOT / "data/reference/products.json"
    products = load_products(products_path)
    tasks_path = _task_path(args.tasks)
    tasks = json.loads(tasks_path.read_text(encoding="utf-8"))

    embedder = get_embedder(settings)
    store = await build_store(products, embedder)
    tools = CatalogTools(DenseRetriever(store, embedder), products)

    results = []
    records = []
    graph = (
        build_catalog_graph(settings, tools, max_steps=6)
        if args.engine == "graph"
        else None
    )
    for task in tasks:
        if args.engine == "graph":
            state = await graph.ainvoke({"question": task["question"]})
            result = score_observation(
                task,
                answer=state.get("answer", ""),
                cited=state.get("cited", []),
                tools_used=state.get("tools", []),
                steps=state.get("steps", 0),
            )
            record = {
                "task": task,
                "engine": "graph",
                "ok": result.ok,
                "note": result.note,
                "answer": state.get("answer", ""),
                "steps": state.get("steps", 0),
                "tools": state.get("tools", []),
                "cited": state.get("cited", []),
                "route": state.get("route"),
                "usage": state.get("usage", {}),
                "trace": "",
            }
        else:
            agent = Agent(get_tool_llm(settings), tools, max_steps=6)
            run = await agent.run(task["question"])
            result = score_run(task, run)
            record = {
                "task": task,
                "engine": "agent",
                "ok": result.ok,
                "note": result.note,
                "answer": run.answer,
                "steps": len(run.steps),
                "tools": [step.tool for step in run.steps],
                "cited": run.cited_ids,
                "route": None,
                "usage": run.usage,
                "trace": format_trace(run),
            }
        results.append(result)
        records.append(record)
        print(f"{'PASS' if result.ok else 'FAIL'}  {task['id']:<34} {result.note}")

    print()
    print(format_agent_report(results))
    total_tokens = sum(record["usage"].get("total_tokens", 0) for record in records)
    median_tokens = statistics.median(
        record["usage"].get("total_tokens", 0) for record in records
    )
    print(
        f"tokens: {total_tokens:,} total, {median_tokens:,.0f} median "
        f"across {len(records)} tasks ({args.engine})"
    )

    out = (
        Path(args.out)
        if args.out
        else ROOT
        / "data/processed"
        / f"agent_eval_{tasks_path.stem.removeprefix('agent_tasks_')}_{args.engine}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDetails -> {out}")

    failed = [r for r in results if not r.ok]
    if failed:
        print("\nFailure traces:")
        for task, record in zip(tasks, records):
            if record["ok"]:
                continue
            print(f"\n{task['id']}: {task['question']}")
            print(record["trace"] or record["note"])
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
