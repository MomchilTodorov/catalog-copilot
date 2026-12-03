"""Pick the dense/lexical fusion weight on the labelled set.

One scalar, five values. This is the smallest possible tuning and it is still
reported in `docs/results.md`, because "hybrid" is not a result -- a weight is.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from catalog_copilot.config import Settings
from catalog_copilot.embed import get_embedder
from catalog_copilot.evaluate import load_queries, run_eval
from catalog_copilot.retrieve import BM25Retriever, DenseRetriever, HybridRetriever
from catalog_copilot.schemas import Product
from catalog_copilot.store import VectorStore, product_record, product_text


async def main() -> None:
    settings = Settings.from_env()
    products = [
        Product.model_validate(x)
        for x in json.loads((ROOT / "data/reference/products.json").read_text(encoding="utf-8"))
    ]
    queries = load_queries(ROOT / "data/eval/queries.json")

    embedder = get_embedder(settings)
    vectors = await embedder.embed([product_text(p) for p in products], kind="document")
    records = [product_record(p) for p in products]
    store = VectorStore()
    for record, vector in zip(records, vectors):
        store.add(record.__class__(record.id, record.text, record.metadata, vector))

    query_vectors = await embedder.embed([q.query for q in queries], kind="query")

    dense = DenseRetriever(store, embedder)
    lexical = BM25Retriever(records)

    base = await run_eval(dense, queries, vectors=query_vectors)
    print(f"dense    recall@5={base['mean_recall']:.1%}  MRR={base['mrr']:.3f}")
    base = await run_eval(lexical, queries, vectors=query_vectors)
    print(f"bm25     recall@5={base['mean_recall']:.1%}  MRR={base['mrr']:.3f}")

    for gate in (False, True):
        for depth in (20, 50):
            for weight in (0.5, 1.0):
                hybrid = HybridRetriever(
                    dense, lexical, weights=(1.0, weight), depth=depth, gate=gate
                )
                report = await run_eval(hybrid, queries, vectors=query_vectors)
                print(
                    f"hybrid   gate={str(gate):<5} depth={depth:<3} bm25_weight={weight:<4} "
                    f"recall@5={report['mean_recall']:.1%}  MRR={report['mrr']:.3f}"
                )


if __name__ == "__main__":
    asyncio.run(main())
