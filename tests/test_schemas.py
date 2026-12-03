from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from catalog_copilot.llm import to_gemini_schema
from catalog_copilot.schemas import Category, Product


def test_valid_product_round_trips(product_dict):
    product = Product.model_validate(product_dict)
    assert product.category is Category.headphones
    assert product.price_usd == pytest.approx(349.99)


def test_rejects_unknown_category(product_dict):
    product_dict["category"] = "spaceship"
    with pytest.raises(ValidationError):
        Product.model_validate(product_dict)


def test_forbids_invented_fields(product_dict):
    product_dict["discount_percent"] = 20
    with pytest.raises(ValidationError):
        Product.model_validate(product_dict)


def test_dedupes_tags_case_insensitively(product_dict):
    product_dict["features"] = ["ANC", "anc", " ANC ", "Battery"]
    product = Product.model_validate(product_dict)
    assert product.features == ["ANC", "Battery"]


def test_summary_must_be_substantive(product_dict):
    product_dict["summary"] = "Nice."
    with pytest.raises(ValidationError):
        Product.model_validate(product_dict)


def test_gemini_schema_is_flat_and_keeps_enums():
    schema = to_gemini_schema(Product.model_json_schema())
    dumped = json.dumps(schema)

    assert "$ref" not in dumped
    assert "$defs" not in dumped
    assert "title" not in dumped

    props = schema["properties"]
    assert props["category"]["enum"] == [c.value for c in Category]
    assert props["features"]["type"] == "array"
    assert props["features"]["items"] == {"type": "string"}
    assert "source_id" in schema["required"]
