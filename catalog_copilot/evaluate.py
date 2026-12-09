"""Retrieval evaluation: the part the certificate skips.

Fifty-eight labelled queries. Recall@k and MRR are cheap to compute and
impossible to argue with, which is exactly what you need before and after every
retrieval change.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from time import perf_counter

from .retrieve import Retriever
from .store import Hit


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
    retriever: Retriever,
    queries: list[EvalQuery],
    k: int = 5,
    *,
    vectors: list[list[float]] | None = None,
    measure_latency: bool = False,
) -> dict:
    """Score one retriever. `vectors` lets the caller embed the query set once."""
    results = []
    for index, query in enumerate(queries):
        vector = vectors[index] if vectors is not None else None
        started = perf_counter()
        hits = await retriever.search(
            query.query,
            k=k,
            category=query.category,
            max_price=query.max_price,
            vector=vector,
        )
        elapsed_ms = (perf_counter() - started) * 1000
        result = {
            "query": query.query,
            "expected": query.expected,
            "got": [h.record.metadata["source_id"] for h in hits],
            "recall": recall_at_k(hits, query.expected, k),
            "rr": reciprocal_rank(hits, query.expected),
        }
        if measure_latency:
            result["search_ms"] = elapsed_ms
        results.append(result)

    report = {
        "retriever": getattr(retriever, "name", type(retriever).__name__),
        "k": k,
        "n": len(results),
        "corpus_size": getattr(retriever, "corpus_size", 0),
        "ceiling": (
            f"k={k} retrieves {k / getattr(retriever, 'corpus_size', 1):.0%} of the corpus"
        ),
        "mean_recall": sum(r["recall"] for r in results) / len(results),
        "mrr": sum(r["rr"] for r in results) / len(results),
        "results": results,
    }
    if measure_latency:
        report["median_search_ms"] = median(item["search_ms"] for item in results)
    return report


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


def format_comparison(reports: dict[str, dict]) -> str:
    lines = [
        f"{'retriever':<10} {'recall@' + str(next(iter(reports.values()))['k']):>10} "
        f"{'MRR':>8}  {'wins':>6}",
        "-" * 40,
    ]
    baseline = reports.get("dense") or next(iter(reports.values()))
    wins = {name: 0 for name in reports}
    for index in range(len(baseline["results"])):
        best = max(reports, key=lambda name: reports[name]["results"][index]["rr"])
        wins[best] += 1

    for name, report in reports.items():
        lines.append(
            f"{name:<10} {report['mean_recall']:>9.1%} {report['mrr']:>8.3f}  "
            f"{wins[name]:>3}/{report['n']}"
        )
    return "\n".join(lines)
