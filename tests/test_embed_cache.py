from __future__ import annotations

from catalog_copilot.embed import EmbeddingCache


def test_cache_round_trips_through_disk(tmp_path):
    path = tmp_path / "embeddings.json"
    cache = EmbeddingCache(path)
    key = EmbeddingCache.key("gemini-embedding-001", "RETRIEVAL_QUERY", "5k monitor")

    cache.put(key, [1.0, 2.0])
    cache.save()

    restored = EmbeddingCache(path)
    assert restored.get(key) == [1.0, 2.0]


def test_keys_separate_task_types():
    """A document vector must never be reused as a query vector."""

    document = EmbeddingCache.key("m", "RETRIEVAL_DOCUMENT", "same text")
    query = EmbeddingCache.key("m", "RETRIEVAL_QUERY", "same text")

    assert document != query


def test_missing_key_returns_none(tmp_path):
    assert EmbeddingCache(tmp_path / "empty.json").get("nope") is None


def test_save_without_changes_writes_nothing(tmp_path):
    path = tmp_path / "embeddings.json"
    EmbeddingCache(path).save()

    assert not path.exists()
