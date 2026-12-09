"""Retrievers, and the fusion rule that combines them.

Implementations behind one protocol, because the eval must be able to
swap them without changing the harness:

- `DenseRetriever`  -- cosine over embeddings (what M2/M3 measured)
- `PgVectorRetriever` -- exact cosine search in PostgreSQL
- `BM25Retriever`   -- lexical; strong on exact tokens like "5K" or "USB-C"
- `HybridRetriever` -- reciprocal rank fusion of the two

RRF is used instead of adding scores because cosine similarity and BM25 scores
are on incomparable scales. RRF only looks at *rank*, which makes it impossible
to weight one retriever twice just because its numbers are bigger.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import Protocol

from .bm25 import BM25
from .embed import Embedder
from .pgstore import PgVectorIndex
from .store import Hit, Record, VectorStore


def passes(record: Record, category: str | None, max_price: float | None) -> bool:
    if category and record.metadata.get("category") != category:
        return False
    if max_price is not None and record.metadata.get("price_usd", 0) > max_price:
        return False
    return True


class Retriever(Protocol):
    name: str

    async def search(
        self,
        query: str,
        k: int = 5,
        *,
        category: str | None = None,
        max_price: float | None = None,
        vector: list[float] | None = None,
    ) -> list[Hit]: ...


class DenseRetriever:
    name = "dense"

    def __init__(self, store: VectorStore, embedder: Embedder):
        self.store = store
        self.embedder = embedder
        self.corpus_size = len(store)

    async def search(self, query, k=5, *, category=None, max_price=None, vector=None):
        if vector is None:
            vector = (await self.embedder.embed([query], kind="query"))[0]
        return self.store.search(vector, k=k, category=category, max_price=max_price)


class PgVectorRetriever:
    name = "pgvector"

    def __init__(self, index: PgVectorIndex, embedder: Embedder, corpus_size: int):
        self.index = index
        self.embedder = embedder
        self.corpus_size = corpus_size

    async def search(self, query, k=5, *, category=None, max_price=None, vector=None):
        if vector is None:
            vector = (await self.embedder.embed([query], kind="query"))[0]
        return await asyncio.to_thread(
            self.index.search, vector, k=k, category=category, max_price=max_price
        )


class BM25Retriever:
    name = "bm25"

    def __init__(self, records: list[Record]):
        if not records:
            raise ValueError("BM25Retriever needs records")
        self.records = {r.id: r for r in records}
        self.corpus_size = len(self.records)
        self.index = BM25({r.id: r.text for r in records})

    async def search(self, query, k=5, *, category=None, max_price=None, vector=None):
        scores = self.index.scores(query)
        hits = [
            Hit(self.records[doc_id], score)
            for doc_id, score in scores.items()
            if passes(self.records[doc_id], category, max_price)
        ]
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]


def reciprocal_rank_fusion(
    rankings: list[list[Hit]], weights: list[float] | None = None, k: int = 60
) -> list[tuple[str, float]]:
    """Score each document by sum(weight / (k + rank)) across rankings."""
    weights = weights or [1.0] * len(rankings)
    fused: dict[str, float] = defaultdict(float)
    for weight, hits in zip(weights, rankings):
        for rank, hit in enumerate(hits, start=1):
            fused[hit.record.id] += weight / (k + rank)
    return sorted(fused.items(), key=lambda item: item[1], reverse=True)


class HybridRetriever:
    """Dense + lexical, fused by rank.

    `depth` is how far down each list feeds the fusion. Fifty is well past any
    k we evaluate at, and keeps a single retriever from dominating by returning
    a long tail of weak matches.
    """

    name = "hybrid"

    def __init__(
        self,
        dense: DenseRetriever,
        lexical: BM25Retriever,
        weights: tuple[float, float] = (1.0, 1.0),
        depth: int = 50,
        rrf_k: int = 60,
        gate: bool = False,
    ):
        self.dense = dense
        self.lexical = lexical
        self.weights = list(weights)
        self.depth = depth
        self.rrf_k = rrf_k
        self.gate = gate
        self.records = lexical.records
        self.corpus_size = len(self.records)

    async def search(self, query, k=5, *, category=None, max_price=None, vector=None):
        dense_hits = await self.dense.search(
            query, self.depth, category=category, max_price=max_price, vector=vector
        )
        lexical_hits = await self.lexical.search(
            query, self.depth, category=category, max_price=max_price
        )
        if self.gate:
            # BM25 may reorder dense's candidates; it may not introduce its own.
            # "portable computer" otherwise drags in every portable speaker.
            allowed = {hit.record.id for hit in dense_hits}
            lexical_hits = [hit for hit in lexical_hits if hit.record.id in allowed]
        fused = reciprocal_rank_fusion([dense_hits, lexical_hits], self.weights, self.rrf_k)
        return [Hit(self.records[doc_id], score) for doc_id, score in fused[:k]]


def build_retrievers(
    store: VectorStore, embedder: Embedder, records: list[Record]
) -> dict[str, Retriever]:
    dense = DenseRetriever(store, embedder)
    lexical = BM25Retriever(records)
    return {
        "dense": dense,
        "bm25": lexical,
        "hybrid": HybridRetriever(dense, lexical),
    }
