"""A deliberately small vector store.

Sixteen documents do not need HNSW, and reading the cosine loop once is worth
more than importing a library. Milestone 4 swaps this for FAISS and measures the
difference -- which only means something if the baseline is honest and simple.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .schemas import Product


@dataclass(frozen=True)
class Record:
    id: str
    text: str
    metadata: dict[str, Any]
    vector: list[float]


@dataclass(frozen=True)
class Hit:
    record: Record
    score: float


def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"dimension mismatch: {len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def product_text(product: Product) -> str:
    """What actually gets embedded.

    Everything a shopper might say belongs here: brand and category (so "Sony"
    and "headphones" both match), summary and features (the substance), and the
    structured attributes (colour, weight) that a text blurb would hide.
    """
    parts = [
        f"{product.brand} {product.name}",
        f"Category: {product.category.value.replace('_', ' ')}",
        product.summary,
        "Visual: " + product.visual_description if product.visual_description else "",
        "Features: " + "; ".join(product.features) if product.features else "",
        "Attributes: " + ", ".join(f"{k}={v}" for k, v in product.attributes.items())
        if product.attributes
        else "",
        "For: " + ", ".join(product.audience + product.use_cases)
        if product.audience or product.use_cases
        else "",
    ]
    return "\n".join(p for p in parts if p)


def product_record(product: Product) -> Record:
    return Record(
        id=product.id,
        text=product_text(product),
        metadata={
            "source_id": product.source_id,
            "category": product.category.value,
            "price_usd": product.price_usd,
            "brand": product.brand,
            "name": product.name,
            "image": product.image_paths[0] if product.image_paths else None,
        },
        vector=[],
    )


class VectorStore:
    def __init__(self, records: list[Record] | None = None):
        self._records: list[Record] = list(records or [])

    def __len__(self) -> int:
        return len(self._records)

    @property
    def records(self) -> list[Record]:
        return list(self._records)

    def add(self, record: Record) -> None:
        if any(r.id == record.id for r in self._records):
            raise ValueError(f"duplicate id: {record.id}")
        if not record.vector:
            raise ValueError(f"record {record.id} has no vector")
        self._records.append(record)

    def search(
        self,
        vector: list[float],
        k: int = 5,
        *,
        category: str | None = None,
        max_price: float | None = None,
    ) -> list[Hit]:
        hits: list[Hit] = []
        for record in self._records:
            if category and record.metadata.get("category") != category:
                continue
            if max_price is not None and record.metadata.get("price_usd", 0) > max_price:
                continue
            hits.append(Hit(record, cosine(vector, record.vector)))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dim": len(self._records[0].vector) if self._records else 0,
            "records": [asdict(r) for r in self._records],
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "VectorStore":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls([Record(**item) for item in payload["records"]])
