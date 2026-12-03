from __future__ import annotations

import copy

import pytest

BASE: dict = {
    "id": "sony-wh-1000xm5",
    "source_id": "src-001",
    "name": "Sony WH-1000XM5",
    "brand": "Sony",
    "category": "headphones",
    "price_usd": 349.99,
    "summary": "Wireless over-ear noise cancelling headphones for commuters and open offices.",
    "features": ["Industry-leading ANC", "30-hour battery"],
    "attributes": {"color": "Midnight Black", "weight": "250 g"},
    "audience": ["commuters"],
    "use_cases": ["flights"],
    "image_paths": ["data/raw/images/src-001.svg"],
}


@pytest.fixture
def product_dict() -> dict:
    return copy.deepcopy(BASE)
