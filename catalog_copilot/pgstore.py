"""PostgreSQL storage for a catalog and its embeddings."""

from __future__ import annotations

import json

from .store import Record


class PgVectorError(RuntimeError):
    """Configuration or data error for the PostgreSQL index."""


def _vector_literal(vector: list[float]) -> str:
    return json.dumps(vector, separators=(",", ":"), allow_nan=False)


class PgVectorIndex:
    def __init__(self, dsn: str, name: str, dimension: int):
        if not dsn:
            raise PgVectorError("Set CATALOG_PGVECTOR_DSN to use PostgreSQL retrieval.")
        self._dsn = dsn
        self.name = name
        self.dimension = dimension

    async def _connect(self):
        try:
            from psycopg import AsyncConnection, OperationalError
        except ImportError as exc:
            raise PgVectorError("Install the pgvector extra with pip install -e '.[pgvector]'.") from exc
        try:
            return await AsyncConnection.connect(self._dsn, connect_timeout=5)
        except OperationalError as exc:
            raise PgVectorError("Could not connect to the configured PostgreSQL database.") from exc

    async def replace(self, records: list[Record]) -> None:
        """Publish a complete index in one transaction, including removal of stale rows."""
        if not records or any(len(record.vector) != self.dimension for record in records):
            raise PgVectorError("Index records must be nonempty and match the embedding dimension.")

        rows = [
            (
                self.name,
                record.id,
                position,
                record.text,
                json.dumps(record.metadata),
                _vector_literal(record.vector),
            )
            for position, record in enumerate(records)
        ]
        async with await self._connect() as conn:
            # The conflict update locks this index row until the replacement commits.
            await conn.execute(
                """
                INSERT INTO catalog_vector_indexes (name, dimension, record_count)
                VALUES (%s, %s, %s)
                ON CONFLICT (name) DO UPDATE SET
                    dimension = EXCLUDED.dimension, record_count = EXCLUDED.record_count
                """,
                (self.name, self.dimension, len(records)),
            )
            await conn.execute(
                "DELETE FROM catalog_vector_records WHERE index_name = %s", (self.name,)
            )
            async with conn.cursor() as cursor:
                await cursor.executemany(
                    """
                    INSERT INTO catalog_vector_records
                        (index_name, id, position, body, metadata, embedding)
                    VALUES (%s, %s, %s, %s, %s::jsonb, %s::vector)
                    """,
                    rows,
                )

    async def size(self) -> int:
        async with await self._connect() as conn:
            result = await conn.execute(
                "SELECT dimension, record_count FROM catalog_vector_indexes WHERE name = %s",
                (self.name,),
            )
            row = await result.fetchone()
        if row is None:
            raise PgVectorError("The PostgreSQL index is empty. Run catalog index --backend pgvector.")
        dimension, count = row
        if dimension != self.dimension:
            raise PgVectorError("The stored dimension does not match the query embedder.")
        return count
