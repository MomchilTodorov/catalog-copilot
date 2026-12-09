"""PostgreSQL storage for a catalog and its embeddings."""

from __future__ import annotations

import json

from .embed import Embedder, GeminiEmbedder
from .store import Hit, Record


class PgVectorError(RuntimeError):
    """Configuration or data error for the PostgreSQL index."""


def _vector_literal(vector: list[float]) -> str:
    return json.dumps(vector, separators=(",", ":"), allow_nan=False)


class PgVectorIndex:
    def __init__(self, dsn: str | None, name: str, dimension: int):
        if not dsn:
            raise PgVectorError("Set CATALOG_PGVECTOR_DSN to use PostgreSQL retrieval.")
        self._dsn = dsn
        self.name = name
        self.dimension = dimension

    @classmethod
    def for_embedder(
        cls, dsn: str | None, embedder: Embedder, *, namespace: str = "catalog"
    ) -> PgVectorIndex:
        model = embedder.model if isinstance(embedder, GeminiEmbedder) else type(embedder).__name__
        return cls(dsn, f"{namespace}:{model}:{embedder.dim}", embedder.dim)

    def _connect(self):
        try:
            from psycopg import Connection, OperationalError
        except ImportError as exc:
            raise PgVectorError("Install the pgvector extra with pip install -e '.[pgvector]'.") from exc
        try:
            return Connection.connect(self._dsn, connect_timeout=5)
        except OperationalError as exc:
            raise PgVectorError("Could not connect to the configured PostgreSQL database.") from exc

    def replace(self, records: list[Record]) -> None:
        """Publish a complete index in one transaction, including removal of stale rows."""
        if not records or any(len(record.vector) != self.dimension for record in records):
            raise PgVectorError("Index records must be nonempty and match the embedding dimension.")

        rows = [
            {
                "id": record.id,
                "position": position,
                "body": record.text,
                "metadata": record.metadata,
                "embedding": record.vector,
            }
            for position, record in enumerate(records)
        ]
        payload = json.dumps(rows, allow_nan=False)
        with self._connect() as conn:
            # The conflict update locks this index row until the replacement commits.
            conn.execute(
                """
                INSERT INTO catalog_vector_indexes (name, dimension, record_count)
                VALUES (%s, %s, %s)
                ON CONFLICT (name) DO UPDATE SET
                    dimension = EXCLUDED.dimension, record_count = EXCLUDED.record_count
                """,
                (self.name, self.dimension, len(records)),
            )
            conn.execute(
                "DELETE FROM catalog_vector_records WHERE index_name = %s", (self.name,)
            )
            conn.execute(
                """
                INSERT INTO catalog_vector_records
                    (index_name, id, position, body, metadata, embedding)
                SELECT %s, id, position, body, metadata, embedding::text::vector
                FROM jsonb_to_recordset(%s::jsonb)
                    AS records(id text, position integer, body text, metadata jsonb, embedding jsonb)
                """,
                (self.name, payload),
            )

    def size(self) -> int:
        with self._connect() as conn:
            result = conn.execute(
                "SELECT dimension, record_count FROM catalog_vector_indexes WHERE name = %s",
                (self.name,),
            )
            row = result.fetchone()
        if row is None:
            raise PgVectorError("The PostgreSQL index is empty. Run catalog index --backend pgvector.")
        dimension, count = row
        if dimension != self.dimension:
            raise PgVectorError("The stored dimension does not match the query embedder.")
        return count

    def search(
        self,
        vector: list[float],
        k: int = 5,
        *,
        category: str | None = None,
        max_price: float | None = None,
    ) -> list[Hit]:
        if len(vector) != self.dimension:
            raise PgVectorError("The query vector does not match the stored dimension.")
        if k <= 0:
            return []

        with self._connect() as conn:
            result = conn.execute(
                """
                SELECT id, body, metadata, embedding::text,
                    CASE WHEN vector_norm(embedding) = 0
                           OR vector_norm(%(vector)s::vector) = 0
                         THEN 0
                         ELSE 1 - (embedding <=> %(vector)s::vector)
                    END AS score
                FROM catalog_vector_records
                WHERE index_name = %(name)s
                  AND (%(category)s::text IS NULL OR metadata->>'category' = %(category)s)
                  AND (%(max_price)s::double precision IS NULL
                       OR COALESCE((metadata->>'price_usd')::double precision, 0) <= %(max_price)s)
                ORDER BY score DESC, position
                LIMIT %(k)s
                """,
                {
                    "vector": _vector_literal(vector),
                    "name": self.name,
                    "category": category or None,
                    "max_price": max_price,
                    "k": k,
                },
            )
            rows = result.fetchall()
        return [
            Hit(Record(record_id, body, metadata, json.loads(embedding)), score)
            for record_id, body, metadata, embedding, score in rows
        ]
