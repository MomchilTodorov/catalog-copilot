from __future__ import annotations

import pytest

from catalog_copilot.schemas import Product
from catalog_copilot.store import Record, VectorStore, cosine, product_record, product_text


def make_record(pid: str, vector: list[float], **meta) -> Record:
    metadata = {"source_id": f"src-{pid}", "category": "headphones", "price_usd": 100.0}
    metadata.update(meta)
    return Record(id=pid, text="", metadata=metadata, vector=vector)


def test_search_ranks_by_cosine_similarity():
    store = VectorStore([make_record("a", [1.0, 0.0]), make_record("b", [0.0, 1.0])])

    hits = store.search([1.0, 0.2], k=2)

    assert [h.record.id for h in hits] == ["a", "b"]
    assert hits[0].score == pytest.approx(0.98, abs=0.01)


def test_metadata_filters_apply_before_ranking():
    store = VectorStore(
        [
            make_record("cheap", [1.0, 0.0], price_usd=100.0),
            make_record("pricey", [1.0, 0.0], price_usd=900.0),
            make_record("laptop", [1.0, 0.0], category="laptop", price_usd=900.0),
        ]
    )

    assert [h.record.id for h in store.search([1.0, 0.0], max_price=200)] == ["cheap"]
    assert [h.record.id for h in store.search([1.0, 0.0], category="laptop")] == ["laptop"]
    assert store.search([1.0, 0.0], category="camera") == []


def test_duplicate_ids_are_rejected():
    store = VectorStore([make_record("a", [1.0, 0.0])])
    with pytest.raises(ValueError):
        store.add(make_record("a", [0.0, 1.0]))


def test_records_without_vectors_are_rejected():
    with pytest.raises(ValueError):
        VectorStore().add(make_record("a", []))


def test_save_and_load_round_trip(tmp_path):
    store = VectorStore([make_record("a", [0.6, 0.8])])
    path = tmp_path / "store.json"

    store.save(path)
    restored = VectorStore.load(path)

    assert len(restored) == 1
    assert restored.search([1.0, 0.0], k=1)[0].record.id == "a"


def test_cosine_handles_dimension_mismatch():
    with pytest.raises(ValueError):
        cosine([1.0], [1.0, 2.0])


def test_product_text_and_metadata_carry_ranking_signals():
    product = Product(
        id="sony-wh-1000xm5",
        source_id="src-001",
        name="Sony WH-1000XM5",
        brand="Sony",
        category="headphones",
        price_usd=349.99,
        summary="Wireless over-ear noise cancelling headphones for commuters and open offices.",
        features=["ANC", "30-hour battery"],
        attributes={"color": "Midnight Black"},
        audience=["commuters"],
    )

    text = product_text(product)
    record = product_record(product)

    assert "Sony" in text and "headphones" in text and "ANC" in text
    assert record.metadata == {
        "source_id": "src-001",
        "category": "headphones",
        "price_usd": 349.99,
        "brand": "Sony",
        "name": "Sony WH-1000XM5",
        "image": None,
    }
