"""Embeddings: one protocol, two implementations.

Gemini for the real thing, a deterministic hashing embedder for offline runs and
tests. The hashing one is a real (weak) embedding -- not a stub -- so the whole
retrieval pipeline can be exercised without a key or a network call.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from pathlib import Path
from typing import Literal, Protocol

import httpx

from .config import Settings
from .net import post_with_retry

EMBED_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"

Kind = Literal["document", "query"]

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOP = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is",
    "it", "of", "on", "or", "that", "the", "to", "with", "you", "your",
}


def tokenize(text: str) -> list[str]:
    """One tokenizer for hashing and BM25.

    Two tokenizers would mean the two retrievers disagree about what a word is,
    and any hybrid result would be part linguistics, part accident.
    """
    return [_stem(t) for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in _STOP]


class Embedder(Protocol):
    dim: int

    async def embed(self, texts: list[str], *, kind: Kind = "document") -> list[list[float]]: ...


class EmbeddingCache:
    """Disk cache keyed by (model, task, text).

    Free tier counts every item in a batch against the quota, so re-running the
    eval three times costs three times as much. The cache makes the second and
    later runs free, which is what makes a tuning grid possible at all.
    """

    def __init__(self, path: Path):
        self.path = path
        self._data: dict[str, list[float]] = {}
        self._dirty = False
        if path.exists():
            self._data = json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def key(model: str, task: str, text: str) -> str:
        blob = f"{model}|{task}|{text}".encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def get(self, key: str) -> list[float] | None:
        return self._data.get(key)

    def put(self, key: str, vector: list[float]) -> None:
        self._data[key] = vector
        self._dirty = True

    def save(self) -> None:
        if not self._dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data), encoding="utf-8")
        self._dirty = False


class GeminiEmbedder:
    """`gemini-embedding-001`, truncated to 768 dimensions for cheap storage."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        dim: int = 768,
        timeout: float = 60.0,
        batch_size: int = 100,
        cache: EmbeddingCache | None = None,
    ):
        self.api_key = api_key
        self.model = model
        self.dim = dim
        self.timeout = timeout
        self.batch_size = batch_size
        self.cache = cache
        # Eval runs three retrievers over the same 58 queries. Without a cache
        # that is three times the quota for identical vectors.
        self._cache: dict[tuple[str, str], list[float]] = {}

    async def _embed_chunk(
        self, client: httpx.AsyncClient, chunk: list[str], task: str
    ) -> list[list[float]]:
        """Embed a batch, splitting it when the free tier says it is too big.

        The rate limit counts *items*, so a 58-query batch can be rejected while
        a single item succeeds. Halving on 429 converges in log2(n) tries and
        costs no more quota than sending the items one at a time.
        """
        payload = {
            "requests": [
                {
                    "model": f"models/{self.model}",
                    "content": {"parts": [{"text": t[:8000]}]},
                    "taskType": task,
                    "outputDimensionality": self.dim,
                }
                for t in chunk
            ]
        }
        resp = await post_with_retry(
            client,
            EMBED_URL.format(model=self.model),
            params={"key": self.api_key},
            json=payload,
        )
        if resp.status_code == 429 and len(chunk) > 1:
            await asyncio.sleep(2.0)
            middle = len(chunk) // 2
            return await self._embed_chunk(client, chunk[:middle], task) + await self._embed_chunk(
                client, chunk[middle:], task
            )
        if resp.status_code >= 400:
            raise RuntimeError(f"Gemini embeddings {resp.status_code}: {resp.text[:400]}")
        return [_normalise(item["values"]) for item in resp.json()["embeddings"]]

    async def embed(self, texts: list[str], *, kind: Kind = "document") -> list[list[float]]:
        task = "RETRIEVAL_DOCUMENT" if kind == "document" else "RETRIEVAL_QUERY"

        def key_for(text: str) -> str:
            return EmbeddingCache.key(self.model, task, text)

        missing: list[str] = []
        for text in dict.fromkeys(texts):
            if (kind, text) in self._cache:
                continue
            cached = self.cache.get(key_for(text)) if self.cache else None
            if cached is not None:
                self._cache[(kind, text)] = cached
            else:
                missing.append(text)

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            for start in range(0, len(missing), self.batch_size):
                chunk = missing[start : start + self.batch_size]
                vectors = await self._embed_chunk(client, chunk, task)
                for text, vector in zip(chunk, vectors):
                    self._cache[(kind, text)] = vector
                    if self.cache:
                        self.cache.put(key_for(text), vector)

        if self.cache:
            self.cache.save()
        return [self._cache[(kind, t)] for t in texts]


class HashingEmbedder:
    """Signed feature hashing over unigrams.

    Deterministic across processes (blake2b, not `hash()`), unit length, and
    good enough to make the retrieval plumbing testable offline. It has no idea
    that "laptop" and "notebook" are related -- that is the point: it shows you
    exactly how much of retrieval quality comes from the embedding model.
    """

    def __init__(self, dim: int = 512):
        self.dim = dim

    async def embed(self, texts: list[str], *, kind: Kind = "document") -> list[list[float]]:
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in tokenize(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            index = value % self.dim
            vector[index] += 1.0 if (value >> 63) & 1 else -1.0
        return _normalise(vector)


def _stem(token: str) -> str:
    """Crude plural stripping. Bad linguistics, decent offline recall."""
    if len(token) > 4 and token.endswith("s"):
        return token[:-1]
    return token


def _normalise(vector: list[float]) -> list[float]:
    norm = sum(v * v for v in vector) ** 0.5
    if norm == 0:
        return vector
    return [v / norm for v in vector]


def get_embedder(settings: Settings) -> Embedder:
    """Offline or keyless runs fall back to hashing instead of failing."""
    if settings.offline or not settings.api_key:
        return HashingEmbedder()
    from .config import ROOT

    return GeminiEmbedder(
        settings.api_key,
        cache=EmbeddingCache(ROOT / "data/cache/embeddings.json"),
    )
