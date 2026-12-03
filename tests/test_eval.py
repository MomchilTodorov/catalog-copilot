from __future__ import annotations

import pytest

from catalog_copilot.evaluate import EvalQuery, recall_at_k, reciprocal_rank, run_eval
from catalog_copilot.store import Hit, Record, VectorStore


def hit(source_id: str) -> Hit:
    return Hit(
        record=Record(id=source_id, text="", metadata={"source_id": source_id}, vector=[]),
        score=1.0,
    )


def test_recall_counts_each_expected_item():
    hits = [hit("src-001"), hit("src-002"), hit("src-003")]

    assert recall_at_k(hits, ["src-001", "src-002"], k=3) == 1.0
    assert recall_at_k(hits, ["src-001", "src-404"], k=3) == 0.5
    assert recall_at_k(hits, ["src-404"], k=3) == 0.0


def test_recall_respects_k():
    hits = [hit("src-009"), hit("src-010")]

    assert recall_at_k(hits, ["src-010"], k=1) == 0.0
    assert recall_at_k(hits, ["src-010"], k=2) == 1.0


def test_reciprocal_rank_uses_first_relevant_position():
    assert reciprocal_rank([hit("src-404"), hit("src-001")], ["src-001"]) == 0.5
    assert reciprocal_rank([hit("src-001")], ["src-001"]) == 1.0
    assert reciprocal_rank([hit("src-404")], ["src-001"]) == 0.0


def test_query_without_expected_results_is_a_bug():
    with pytest.raises(ValueError):
        recall_at_k([hit("src-001")], [], k=5)


def test_eval_query_accepts_optional_filters():
    query = EvalQuery(
        query="coffee under 400",
        expected=["src-008"],
        max_price=400,
        category="coffee_maker",
    )
    assert query.max_price == 400


class FakeRetriever:
    """Always returns the same two records, in a fixed order."""

    name = "fake"
    corpus_size = 2

    def __init__(self, vectors: dict[str, list[float]]):
        self._vectors = vectors

    async def search(self, query, k=5, *, category=None, max_price=None, vector=None):
        records = [
            Record(id="hit", text="", metadata={"source_id": "src-1"}, vector=[1.0, 0.0]),
            Record(id="other", text="", metadata={"source_id": "src-2"}, vector=[0.0, 1.0]),
        ]
        return [Hit(record, 1.0) for record in records[:k]]


async def test_run_eval_returns_metrics_and_corpus_context():
    retriever = FakeRetriever({})

    report = await run_eval(
        retriever, [EvalQuery(query="noise cancelling", expected=["src-1"])], k=1
    )

    assert report["mean_recall"] == 1.0
    assert report["mrr"] == 1.0
    assert report["corpus_size"] == 2
    assert report["retriever"] == "fake"
    assert "ceiling" in report
