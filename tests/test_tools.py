"""The tool surface is the agent's entire API, so test the surface, not the loop.

Every handler here returns data or an `{"error": ...}` value. Nothing raises on
bad input, because a model that gets a traceback cannot recover; a model that
gets `valid_categories` can.
"""

from __future__ import annotations

import pytest

from catalog_copilot.schemas import Product
from catalog_copilot.store import Hit, product_record
from catalog_copilot.tools import CatalogTools


class FakeRetriever:
    def __init__(self, products: list[Product], hits: int = 2):
        self.products = products
        self.hits = hits
        self.calls: list[dict] = []

    async def search(self, query, k=5, *, category=None, max_price=None, vector=None):
        self.calls.append(
            {"query": query, "k": k, "category": category, "max_price": max_price}
        )
        return [Hit(product_record(p), 1.0 - i / 10) for i, p in enumerate(self.products[: self.hits])]


@pytest.fixture
def products(product_dict) -> list[Product]:
    first = Product.model_validate(product_dict)
    second = Product.model_validate(
        {
            **product_dict,
            "id": "dell-ultrasharp-27",
            "source_id": "src-002",
            "name": "Dell UltraSharp 27",
            "brand": "Dell",
            "category": "monitor",
            "price_usd": 499.0,
            "summary": "A 27-inch 4K monitor for spreadsheets, code and photo editing.",
        }
    )
    return [first, second]


@pytest.fixture
def tools(products) -> CatalogTools:
    return CatalogTools(FakeRetriever(products), products)


async def test_search_returns_compact_data(tools):
    result = await tools.search_catalog("noise cancelling headphones")
    assert "error" not in result
    first = result["results"][0]
    assert first["id"] == "sony-wh-1000xm5"
    assert first["name"] == "Sony WH-1000XM5"
    assert first["price_usd"] == 349.99
    # A summary, not the whole embedded document.
    assert len(first["summary"]) <= 220


async def test_search_passes_filters_and_clamps_k(tools):
    retriever = tools.retriever
    await tools.search_catalog("monitor", category="monitor", max_price=600, k=99)
    call = retriever.calls[-1]
    assert call["category"] == "monitor"
    assert call["max_price"] == 600
    assert call["k"] == 10


async def test_search_rejects_unknown_category_and_names_the_valid_ones(tools):
    result = await tools.search_catalog("monitor", category="monitors")
    assert "error" in result
    assert "monitor" in result["valid_categories"]
    assert tools.retriever.calls == []


async def test_search_rejects_empty_query_and_bad_price(tools):
    assert "error" in await tools.search_catalog("   ")
    assert "error" in await tools.search_catalog("monitor", max_price=0)


async def test_search_says_so_when_nothing_matches(products):
    tools = CatalogTools(FakeRetriever(products, hits=0), products)
    result = await tools.search_catalog("hovercraft")
    assert result["results"] == []
    assert "broader" in result["note"]


async def test_get_product_returns_full_record(tools):
    result = await tools.get_product("sony-wh-1000xm5")
    assert result["brand"] == "Sony"
    assert result["attributes"]["color"] == "Midnight Black"
    assert result["use_cases"] == ["flights"]


async def test_get_product_unknown_id_is_a_recoverable_value(tools):
    result = await tools.get_product("nope")
    assert "error" in result
    assert "search_catalog" in result["hint"]


async def test_compare_aligns_attribute_keys_and_reports_missing(tools):
    result = await tools.compare_products(["sony-wh-1000xm5", "dell-ultrasharp-27", "ghost"])
    assert len(result["products"]) == 2
    assert result["missing"] == ["ghost"]
    keys = set(result["products"][0]["attributes"])
    assert keys == set(result["products"][1]["attributes"])
    assert "color" in keys


async def test_compare_with_no_known_ids_is_an_error(tools):
    result = await tools.compare_products(["ghost", "phantom"])
    assert "error" in result
    assert result["missing"] == ["ghost", "phantom"]


async def test_list_categories_counts_and_price_ranges(tools):
    result = await tools.list_categories()
    by_name = {c["category"]: c for c in result["categories"]}
    assert by_name["headphones"]["products"] == 1
    assert by_name["monitor"]["price_range_usd"] == [499.0, 499.0]


async def test_unknown_tool_and_bad_arguments_are_values_not_exceptions(tools):
    unknown = await tools.call("delete_everything", {})
    assert unknown["error"].startswith("unknown tool")
    assert "search_catalog" in unknown["available_tools"]

    bad = await tools.call("search_catalog", {"wrong": "shape"})
    assert "bad arguments" in bad["error"]


async def test_every_spec_is_a_usable_declaration(tools):
    specs = tools.specs()
    assert {s.name for s in specs} == {
        "search_catalog",
        "get_product",
        "compare_products",
        "list_categories",
    }
    for spec in specs:
        assert spec.description
        assert spec.parameters["type"] == "object"
        assert set(spec.parameters.get("required", [])) <= set(spec.parameters["properties"])
