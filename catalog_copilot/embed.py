"""Embeddings: one protocol, two implementations.

Gemini for the real thing, a deterministic hashing embedder for offline runs and
tests. The hashing one is a real (weak) embedding -- not a stub -- so the whole
retrieval pipeline can be exercised without a key or a network call.
"""

from __future__ import annotations

import hashlib
import re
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


class Embedder(Protocol):
    dim: int

    async def embed(self, texts: list[str], *, kind: Kind = "document") -> list[list[float]]: ...


class GeminiEmbedder:
    """`gemini-embedding-001`, truncated to 768 dimensions for cheap storage."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        dim: int = 768,
        timeout: float = 60.0,
        batch_size: int = 100,
    ):
        self.api_key = api_key
        self.model = model
        self.dim = dim
        self.timeout = timeout
        self.batch_size = batch_size

    async def embed(self, texts: list[str], *, kind: Kind = "document") -> list[list[float]]:
        task = "RETRIEVAL_DOCUMENT" if kind == "document" else "RETRIEVAL_QUERY"
        out: list[list[float]] = []

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            for start in range(0, len(texts), self.batch_size):
                chunk = texts[start : start + self.batch_size]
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
                if resp.status_code >= 400:
                    raise RuntimeError(f"Gemini embeddings {resp.status_code}: {resp.text[:400]}")
                data = resp.json()
                out.extend(_normalise(item["values"]) for item in data["embeddings"])

        return out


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
        for token in _TOKEN_RE.findall(text.lower()):
            token = _stem(token)
            if len(token) < 2 or token in _STOP:
                continue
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
    return GeminiEmbedder(settings.api_key)
