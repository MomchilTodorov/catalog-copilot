"""M7: CrewAI against the hand-written M5 agent and the M6 graph.

CrewAI owns the loop and the hand-off between a researcher (tools) and a writer
(no tools). The other two engines are measured in `compare_engines.py`; this
script reuses those numbers and adds the crew on the same ten tasks.

    python scripts/compare_frameworks.py
    python scripts/compare_frameworks.py --limit 1   # smoke test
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

from catalog_copilot.agent_eval import score_observation
from catalog_copilot.catalog import load_products
from catalog_copilot.config import Settings
from catalog_copilot.crew import run_crew_with_retry
from catalog_copilot.embed import get_embedder
from catalog_copilot.graph import allowed_prices, ungrounded_prices
from catalog_copilot.index import build_store
from catalog_copilot.retrieve import DenseRetriever
from catalog_copilot.tools import CatalogTools


def loc(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").splitlines())


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    settings = Settings.from_env()
    products_path = ROOT / "data/processed/products.json"
    if not products_path.exists():
        products_path = ROOT / "data/reference/products.json"
    products = load_products(products_path)
    tasks = json.loads((ROOT / "data/eval/agent_tasks.json").read_text(encoding="utf-8"))
    if args.limit:
        tasks = tasks[: args.limit]

    embedder = get_embedder(settings)
    store = await build_store(products, embedder)
    tools = CatalogTools(DenseRetriever(store, embedder), products)

    rows: list[dict] = []
    for task in tasks:
        started = time.perf_counter()
        result = await asyncio.to_thread(
            run_crew_with_retry, settings, tools, task["question"]
        )
        elapsed = time.perf_counter() - started
        scored = score_observation(
            task,
            answer=result["answer"],
            cited=result["cited"],
            tools_used=result["tools"],
            steps=len(result["log"]),
        )
        bad = ungrounded_prices(
            result["answer"],
            [*result["prices"], *allowed_prices(task["question"])],
        )
        rows.append(
            {
                "id": task["id"],
                "ok": scored.ok,
                "steps": scored.steps,
                "ungrounded": bad,
                "answer": result["answer"],
                "research": result["research"],
                "tools": result["tools"],
                "cited": result["cited"],
                "tokens": result["tokens"],
                "requests": result["requests"],
                "seconds": elapsed,
            }
        )
        print(
            f"  {'PASS' if scored.ok else 'FAIL'}  {task['id']:<34} "
            f"{elapsed:5.1f}s  tools={','.join(result['tools']) or 'none'}"
        )

    passed = sum(1 for row in rows if row["ok"])
    grounded = sum(1 for row in rows if not row["ungrounded"])
    summary = {
        "engine": "crewai",
        "pass": passed,
        "grounded": grounded,
        "median_steps": statistics.median(row["steps"] for row in rows),
        "median_seconds": round(statistics.median(row["seconds"] for row in rows), 1),
        "median_requests": statistics.median(row["requests"] for row in rows),
        "median_tokens": statistics.median(row["tokens"] for row in rows),
        "total_tokens": sum(row["tokens"] for row in rows),
        "loc": {
            "crew.py": loc(ROOT / "catalog_copilot/crew.py"),
            "agent.py": loc(ROOT / "catalog_copilot/agent.py"),
            "graph.py": loc(ROOT / "catalog_copilot/graph.py"),
        },
    }

    print(f"\nCrewAI: {passed}/{len(rows)} pass, {grounded}/{len(rows)} grounded")
    print(
        f"median {summary['median_requests']} model requests, "
        f"{summary['median_tokens']} tokens per question"
    )
    print(
        f"lines: crew.py={summary['loc']['crew.py']} "
        f"agent.py={summary['loc']['agent.py']} graph.py={summary['loc']['graph.py']}"
    )

    out = ROOT / "data/processed/compare_frameworks.json"
    out.write_text(json.dumps({"crewai": rows, "summary": summary}, indent=2), encoding="utf-8")
    print(f"Details -> {out}")
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
