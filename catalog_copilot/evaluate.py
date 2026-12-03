"""Retrieval evaluation: the part the certificate skips.

Twenty queries with known-correct products. Recall@k and MRR are cheap to
compute and impossible to argue with, which is exactly what you need before and
after every retrieval change.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .embed import Embedder
from .store import Hit, VectorStore


@dataclass(frozen=True)
class EvalQuery:
    query: str
    expected: list[str]  # source_ids, not product ids: stable across extractors
    category: str | None = None
    max_price: float | None = None
    note: str = ""


def load_queries(path: Path) -> list[EvalQuery]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [EvalQuery(**item) for item in payload]


def recall_at_k(hits: list[Hit], expected: list[str], k: int = 5) -> float:
    if not expected:
        raise ValueError("query has no expected results")
    found = {h.record.metadata["source_id"] for h in hits[:k]}
    return len(found & set(expected)) / len(expected)


def reciprocal_rank(hits: list[Hit], expected: list[str]) -> float:
    expected_set = set(expected)
    for rank, hit in enumerate(hits, start=1):
        if hit.record.metadata["source_id"] in expected_set:
            return 1.0 / rank
    return 0.0


async def run_eval(
    store: VectorStore,
    embedder: Embedder,
    queries: list[EvalQuery],
    k: int = 5,
) -> dict:
    vectors = await embedder.embed([q.query for q in queries], kind="query")

    results = []
    for query, vector in zip(queries, vectors):
        hits = store.search(vector, k=k, category=query.category, max_price=query.max_price)
        results.append(
            {
                "query": query.query,
                "expected": query.expected,
                "got": [h.record.metadata["source_id"] for h in hits],
                "recall": recall_at_k(hits, query.expected, k),
                "rr": reciprocal_rank(hits, query.expected),
            }
        )

    return {
        "k": k,
        "n": len(results),
        "corpus_size": len(store),
        "ceiling": (
            f"k={k} retrieves {k / len(store):.0%} of the corpus; "
            "recall is optimistic until the catalog grows"
        ),
        "mean_recall": sum(r["recall"] for r in results) / len(results),
        "mrr": sum(r["rr"] for r in results) / len(results),
        "results": results,
    }


def format_report(report: dict) -> str:
    lines = [f"{'query':<58} {'recall':>7}  {'rr':>5}  top-3"]
    lines.append("-" * 100)
    for item in report["results"]:
        top = ", ".join(item["got"][:3])
        mark = "ok " if item["recall"] == 1 else "MISS"
        lines.append(f"{item['query'][:56]:<58} {item['recall']:>6.0%} {item['rr']:>7.2f}  {mark} {top}")
    lines.append("-" * 100)
    lines.append(
        f"n={report['n']}  k={report['k']}  "
        f"recall@{report['k']}={report['mean_recall']:.1%}  MRR={report['mrr']:.3f}"
    )
    if report.get("ceiling"):
        lines.append(f"note: {report['ceiling']}")
    return "\n".join(lines)
