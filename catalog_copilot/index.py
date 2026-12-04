"""One place that turns `Product` records into a searchable index.

Both the CLI and the Gradio app need this, and they must agree on the text that
gets embedded -- otherwise the demo and the eval are measuring different things.
"""

from __future__ import annotations

from dataclasses import replace

from .embed import Embedder
from .schemas import Product
from .store import VectorStore, product_record, product_text


async def build_store(products: list[Product], embedder: Embedder) -> VectorStore:
    vectors = await embedder.embed([product_text(p) for p in products], kind="document")
    store = VectorStore()
    for product, vector in zip(products, vectors):
        store.add(replace(product_record(product), vector=vector))
    return store
