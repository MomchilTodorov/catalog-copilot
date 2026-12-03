from __future__ import annotations

import math

import pytest

from catalog_copilot.embed import HashingEmbedder


async def test_hashing_is_deterministic_and_unit_length():
    embedder = HashingEmbedder(dim=256)
    (first,) = await embedder.embed(["noise cancelling headphones"])
    (second,) = await embedder.embed(["noise cancelling headphones"])

    assert first == second
    assert math.isclose(sum(x * x for x in first) ** 0.5, 1.0, rel_tol=1e-9)


async def test_related_text_scores_above_unrelated():
    embedder = HashingEmbedder()
    query, related, unrelated = await embedder.embed(
        [
            "noise cancelling headphones for flights",
            "wireless headphones with noise cancelling and 30 hour battery",
            "espresso machine with a built in grinder",
        ],
        kind="query",
    )

    from catalog_copilot.store import cosine

    assert cosine(query, related) > cosine(query, unrelated)


async def test_naive_stemming_matches_plurals():
    embedder = HashingEmbedder()
    singular, plural = await embedder.embed(["student laptop", "students laptops"])

    from catalog_copilot.store import cosine

    assert cosine(singular, plural) > 0.9


@pytest.mark.parametrize("text", ["", "the and of"])
async def test_empty_vocabulary_does_not_divide_by_zero(text):
    (vector,) = await HashingEmbedder(dim=64).embed([text])
    assert all(v == 0.0 for v in vector)
