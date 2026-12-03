"""Warm the embedding cache from an existing index.

The index already holds document vectors that cost quota to produce. Re-deriving
them wastes the free tier, so copy them into the cache instead.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from catalog_copilot.embed import EmbeddingCache

MODEL = "gemini-embedding-001"
store_path = ROOT / "data/index/store.json"
cache_path = ROOT / "data/cache/embeddings.json"

payload = json.loads(store_path.read_text(encoding="utf-8"))
cache = EmbeddingCache(cache_path)

added = 0
for record in payload["records"]:
    key = EmbeddingCache.key(MODEL, "RETRIEVAL_DOCUMENT", record["text"])
    if cache.get(key) is None:
        cache.put(key, record["vector"])
        added += 1

cache.save()
print(f"cached {added} document vectors from {store_path.name}; total {len(cache._data)}")
