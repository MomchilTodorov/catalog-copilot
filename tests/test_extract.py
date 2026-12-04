from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from catalog_copilot.extract import (
    ExtractionError,
    extract_with_repair,
    heuristic_extract,
    slugify,
)
from catalog_copilot.llm import MockLLM
from catalog_copilot.schemas import RawListing

ROOT = Path(__file__).resolve().parent.parent
RAW = json.loads((ROOT / "data/raw/products.json").read_text(encoding="utf-8"))
LISTING = RawListing(source_id="src-001", raw_text="Sony WH-1000XM5 headphones. $349.99")


async def test_uses_model_output(product_dict):
    llm = MockLLM([product_dict])
    product = await extract_with_repair(LISTING, llm)
    assert product.name == "Sony WH-1000XM5"
    assert llm.calls[0]["schema"]["title"] == "ExtractedProduct"
    # The boundary returns a dict even though the model may answer with a list.
    assert product.attributes == {"color": "Midnight Black", "weight": "250 g"}


async def test_attribute_pairs_fold_into_a_dict(product_dict):
    payload = copy.deepcopy(product_dict)
    payload["attributes"] = [
        {"name": "color", "value": "Midnight Black"},
        {"name": "weight", "value": "250 g"},
    ]
    product = await extract_with_repair(LISTING, MockLLM([payload]))
    assert product.attributes["weight"] == "250 g"


async def test_repairs_a_single_bad_answer(product_dict):
    bad = copy.deepcopy(product_dict)
    bad["category"] = "spaceship"
    llm = MockLLM([bad, product_dict])

    product = await extract_with_repair(LISTING, llm)

    assert product.category.value == "headphones"
    assert len(llm.calls) == 2
    assert "failed validation" in llm.calls[1]["prompt"]


async def test_gives_up_after_attempts(product_dict):
    bad = copy.deepcopy(product_dict)
    bad["price_usd"] = -1
    llm = MockLLM([bad, bad])

    with pytest.raises(ExtractionError):
        await extract_with_repair(LISTING, llm, attempts=2)
    assert len(llm.calls) == 2


def test_heuristic_covers_every_listing():
    for item in RAW:
        product = heuristic_extract(RawListing.model_validate(item))
        assert product.price_usd > 0, item["source_id"]
        assert 40 <= len(product.summary) <= 400, item["source_id"]
        assert product.brand, item["source_id"]
        assert product.image_paths == item["image_paths"]
        assert len(product.id) <= 60, (item["source_id"], product.id)


def test_heuristic_trims_names_at_safe_boundaries():
    by_id = {
        item["source_id"]: heuristic_extract(RawListing.model_validate(item))
        for item in RAW
    }
    assert by_id["src-004"].name == "Dell XPS 13 Plus laptop"
    assert by_id["src-014"].name == "Keychron Q1 Pro mechanical keyboard"
    # The comma inside the parentheses must not be treated as a cut point.
    assert by_id["src-003"].name == "Apple MacBook Air 13-inch (M3, 2024)"


def test_heuristic_category_ties_are_broken_by_first_mention():
    by_id = {
        item["source_id"]: heuristic_extract(RawListing.model_validate(item))
        for item in RAW
    }
    # "camera" also appears in the Peak Design text; "backpack" comes first.
    assert by_id["src-011"].category.value == "backpack"
    assert by_id["src-015"].category.value == "smartwatch"
    assert by_id["src-007"].category.value == "coffee_maker"


def test_slugify_normalises_input():
    assert slugify("Sony WH-1000XM5") == "sony-wh-1000xm5"
    assert slugify("  Anker 737 / PowerCore!! ") == "anker-737-powercore"
