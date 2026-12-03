from __future__ import annotations

import pytest

from catalog_copilot.retrieve import (    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    reciprocal_rank_fusion,
)
from catalog_copilot.store import Hit, Record, VectorStore


def record(pid: str, text: str, vector: list[float], **meta) -> Record:
    metadata = {"source_id": pid, "category": "monitor", "price_usd": 500.0}
    metadata.update(meta)
    return Record(id=pid, text=text, metadata=metadata, vector=vector)


@pytest.fixture
def records() -> list[Record]:
    return [
        record("cheap-4k", "27-inch 4k monitor usb-c", [0.9, 0.1]),
        record("five-k", "27-inch 5k monitor for photo editing", [0.1, 0.9]),
        record("headphones", "noise cancelling headphones", [0.5, 0.5], category="headphones"),
    ]


def test_rrf_rewards_agreement_between_rankings():
    first = [Hit(record("a", "", [1.0]), 0.9), Hit(record("b", "", [1.0]), 0.8)]
    second = [Hit(record("b", "", [1.0]), 5.0), Hit(record("c", "", [1.0]), 1.0)]

    fused = dict(reciprocal_rank_fusion([first, second], k=0))

    assert fused["b"] == pytest.approx(1 / 2 + 1 / 1)
    assert fused["b"] > fused["a"] > fused["c"]


class ConstantEmbedder:
    """2-d embedding that ignores the text: dense ranking is arbitrary here.

    The point of the hybrid test is that lexical evidence rescues a query the
    vector has no opinion about, so the vector must have no opinion.
    """

    dim = 2

    async def embed(self, texts, *, kind="document"):
        return [[1.0, 0.0] for _ in texts]


async def test_bm25_retriever_applies_metadata_filters(records):
    retriever = BM25Retriever(records)

    hits = await retriever.search("headphones", k=3, category="monitor")

    assert hits == []
    hits = await retriever.search("headphones", k=3, category="headphones")
    assert [h.record.id for h in hits] == ["headphones"]


async def test_hybrid_beats_dense_on_an_exact_token(records):
    """The dense vectors here are toy vectors, so lexical wins outright."""

    store = VectorStore(records)
    dense = DenseRetriever(store, ConstantEmbedder())
    lexical = BM25Retriever(records)
    hybrid = HybridRetriever(dense, lexical)

    query = "5k"
    dense_hits = await dense.search(query, k=3)
    hybrid_hits = await hybrid.search(query, k=3)

    assert dense_hits[0].record.id != "five-k"
    assert hybrid_hits[0].record.id == "five-k"


async def test_hybrid_respects_filters(records):
    store = VectorStore(records)
    hybrid = HybridRetriever(DenseRetriever(store, ConstantEmbedder()), BM25Retriever(records))

    hits = await hybrid.search("monitor", k=5, max_price=600)

    assert hits
    assert all(h.record.metadata["price_usd"] <= 600 for h in hits)


async def test_gate_stops_lexical_from_introducing_new_documents(records):
    """With the gate on, BM25 can reorder dense candidates but not add to them."""

    store = VectorStore(records)
    dense = DenseRetriever(store, ConstantEmbedder())
    lexical = BM25Retriever(records)

    # depth=1 means dense offers only its top hit ("cheap-4k"); BM25's top hit
    # for "5k" is a different document.
    gated = await HybridRetriever(dense, lexical, depth=1, gate=True).search("5k", k=3)
    ungated = await HybridRetriever(dense, lexical, depth=1, gate=False).search("5k", k=3)

    assert [h.record.id for h in gated] == ["cheap-4k"]
    assert "five-k" in [h.record.id for h in ungated]
