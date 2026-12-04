"""Run the agent over a fixed task list and score what it actually did.

Ten questions, ten declared expectations. This is the agent equivalent of the
retrieval eval: it costs a handful of API calls and turns "the demo worked" into
a number with a failure list.

    python scripts/eval_agent.py
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from catalog_copilot.agent import Agent, format_trace, get_tool_llm
from catalog_copilot.agent_eval import format_agent_report, score_run
from catalog_copilot.catalog import load_products
from catalog_copilot.config import Settings
from catalog_copilot.embed import get_embedder
from catalog_copilot.index import build_store
from catalog_copilot.retrieve import DenseRetriever
from catalog_copilot.tools import CatalogTools


async def main() -> int:
    settings = Settings.from_env()
    products_path = ROOT / "data/processed/products.json"
    if not products_path.exists():
        products_path = ROOT / "data/reference/products.json"
    products = load_products(products_path)
    tasks = json.loads((ROOT / "data/eval/agent_tasks.json").read_text(encoding="utf-8"))

    embedder = get_embedder(settings)
    store = await build_store(products, embedder)
    agent = Agent(
        get_tool_llm(settings),
        CatalogTools(DenseRetriever(store, embedder), products),
        max_steps=6,
    )

    results = []
    records = []
    for task in tasks:
        run = await agent.run(task["question"])
        result = score_run(task, run)
        results.append(result)
        records.append(
            {
                "task": task,
                "ok": result.ok,
                "note": result.note,
                "answer": run.answer,
                "steps": [{"tool": s.tool, "args": s.args} for s in run.steps],
                "cited": run.cited_ids,
                "trace": format_trace(run),
            }
        )
        print(f"{'PASS' if result.ok else 'FAIL'}  {task['id']:<34} {result.note}")

    print()
    print(format_agent_report(results))

    out = ROOT / "data/processed/agent_eval.json"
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
            print(record["trace"])
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
