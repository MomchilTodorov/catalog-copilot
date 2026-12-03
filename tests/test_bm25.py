from __future__ import annotations

from catalog_copilot.bm25 import BM25


DOCS = {
    "a": "27-inch 4K monitor with USB-C power delivery",
    "b": "27-inch 5K monitor for photo editing",
    "c": "wireless noise cancelling headphones with 30 hour battery",
}


def test_exact_rare_token_wins():
    index = BM25(DOCS)

    scores = index.scores("5K monitor")

    assert scores["b"] > scores["a"]
    assert "c" not in scores


def test_documents_without_query_terms_score_nothing():
    index = BM25(DOCS)

    assert index.scores("espresso grinder") == {}


def test_terms_appearing_everywhere_carry_little_weight():
    index = BM25(
        {
            "a": "monitor 4k monitor panel",
            "b": "monitor 5k panel",
            "c": "headphones monitor? no",
        }
    )

    # "panel" is rare, "monitor" is common: the rare term should dominate.
    scores = index.scores("monitor panel")
    assert scores["b"] > scores["c"]


def test_empty_corpus_is_rejected():
    import pytest

    with pytest.raises(ValueError):
        BM25({})
