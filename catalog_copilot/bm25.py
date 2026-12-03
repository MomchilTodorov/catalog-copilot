"""BM25, in about forty lines.

Sparse retrieval exists because embeddings are bad at one thing: exact tokens
that carry the answer. A query for "USB-C" or "5K" or "32 GB" has a lexical
target, and a 768-dimensional vector smears it. BM25 ranks those precisely.

The parameters are the textbook ones -- k1=1.5, b=0.75 -- and deliberately not
tuned. Tuning BM25 on 58 queries would fit the eval, not the catalogue.
"""

from __future__ import annotations

import math
from collections import Counter

from .embed import tokenize


class BM25:
    def __init__(self, docs: dict[str, str], k1: float = 1.5, b: float = 0.75):
        if not docs:
            raise ValueError("BM25 needs at least one document")

        self.k1 = k1
        self.b = b
        self._tokens: dict[str, list[str]] = {doc_id: tokenize(text) for doc_id, text in docs.items()}
        self._tf: dict[str, Counter[str]] = {doc_id: Counter(t) for doc_id, t in self._tokens.items()}
        self._length: dict[str, int] = {doc_id: len(t) for doc_id, t in self._tokens.items()}
        self._avgdl = sum(self._length.values()) / len(self._length)

        document_freq: Counter[str] = Counter()
        for tokens in self._tokens.values():
            document_freq.update(set(tokens))
        n = len(self._tokens)
        self._idf = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in document_freq.items()
        }

    def scores(self, query: str) -> dict[str, float]:
        terms = tokenize(query)
        scores: dict[str, float] = {}
        for doc_id, tf in self._tf.items():
            length = self._length[doc_id]
            score = 0.0
            for term in terms:
                frequency = tf.get(term, 0)
                if frequency == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denominator = frequency + self.k1 * (1 - self.b + self.b * length / self._avgdl)
                score += idf * frequency * (self.k1 + 1) / denominator
            if score > 0:
                scores[doc_id] = score
        return scores
