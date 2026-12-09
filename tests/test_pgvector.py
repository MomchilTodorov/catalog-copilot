from __future__ import annotations

import os
from uuid import uuid4

import pytest

from catalog_copilot.pgstore import PgVectorError, PgVectorIndex
from catalog_copilot.store import Record, VectorStore


def test_index_rejects_mixed_dimensions_before_connecting():
    index = PgVectorIndex("unused", "test", 2)
    with pytest.raises(PgVectorError, match="embedding dimension"):
        index.replace([Record("wrong", "", {}, [1.0])])


def test_postgres_replacement_and_filtered_cosine_search():
    dsn = os.getenv("CATALOG_TEST_PGVECTOR_DSN")
    if not dsn:
        pytest.skip("Set CATALOG_TEST_PGVECTOR_DSN to run PostgreSQL integration checks")
    from psycopg import Connection

    index = PgVectorIndex(dsn, f"test-{uuid4().hex}", 2)
    records = [
        Record("expensive", "", {"category": "headphone", "price_usd": 299}, [1.0, 0.0]),
        Record("value", "", {"category": "headphone", "price_usd": 100}, [0.8, 0.6]),
        Record("speaker", "", {"category": "speaker", "price_usd": 80}, [1.0, 0.0]),
        Record("zero", "", {"category": "headphone", "price_usd": 60}, [0.0, 0.0]),
    ]
    try:
        index.replace(records)
        index.replace(records)
        assert index.size() == len(records)

        filters = {"category": "headphone", "max_price": 100}
        expected = VectorStore(records).search([1.0, 0.0], **filters)
        actual = index.search([1.0, 0.0], **filters)
        assert [hit.record.id for hit in actual] == [hit.record.id for hit in expected]
        assert [hit.score for hit in actual] == pytest.approx([hit.score for hit in expected])
        assert [hit.score for hit in index.search([0.0, 0.0])] == [0] * len(records)

        index.replace(records[1:3])
        assert index.size() == 2
        assert {hit.record.id for hit in index.search([1.0, 0.0])} == {"value", "speaker"}
    finally:
        with Connection.connect(dsn, connect_timeout=5) as conn:
            conn.execute("DELETE FROM catalog_vector_indexes WHERE name = %s", (index.name,))
