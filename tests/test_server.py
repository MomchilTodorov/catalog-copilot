"""HTTP boundary: the same tools over JSON, with status codes a client can branch on.

The MCP server returns errors as values because a model reads them. An
integration reads status codes, so this layer keeps the shapes and adds HTTP
semantics: 404 for a product that does not exist, 422 for a category that does
not exist, 429 with `Retry-After` when the demo budget is spent.

The catalogue is stubbed here on purpose -- these tests pin the HTTP contract,
not the retriever, which `test_retrieve.py` already covers.
"""

from __future__ import annotations

import dataclasses

import pytest
from fastapi.testclient import TestClient

from catalog_copilot.config import RateLimits, Settings
from catalog_copilot.ratelimit import RateLimiter
from catalog_copilot.schemas import Product
from catalog_copilot.server import Catalog, create_app
from catalog_copilot.store import Hit, product_record
from catalog_copilot.tools import CatalogTools


class StubRetriever:
    def __init__(self, products: list[Product]):
        self.products = products

    async def search(self, query, k=5, *, category=None, max_price=None, vector=None):
        hits = [Hit(product_record(p), 1.0 - i * 0.1) for i, p in enumerate(self.products)]
        return hits[:k]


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


def make_catalog(products: list[Product], limiter: RateLimiter | None = None) -> Catalog:
    retriever = StubRetriever(products)
    return Catalog(
        settings=Settings(offline=True),
        products=products,
        retriever=retriever,
        tools=CatalogTools(retriever, products),
        limiter=limiter or RateLimiter(RateLimits.from_env()),
        built_at="test",
    )


def client(catalog: Catalog) -> TestClient:
    return TestClient(create_app(catalog=catalog, mount_ui=False))


def test_health_reports_what_is_serving(products):
    with client(make_catalog(products)) as http:
        body = http.get("/healthz").json()
    assert body["status"] == "ok"
    assert body["products"] == 2
    assert body["backend"] == "dense"
    assert body["ui"] is False


def test_search_echoes_the_query_and_orders_by_score(products):
    with client(make_catalog(products)) as http:
        response = http.get("/api/search", params={"query": "headphones", "k": 2})
    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "headphones"
    assert [hit["id"] for hit in body["results"]] == ["sony-wh-1000xm5", "dell-ultrasharp-27"]
    assert body["results"][0]["score"] > body["results"][1]["score"]


def test_unknown_category_is_a_422_that_lists_the_valid_ones(products):
    with client(make_catalog(products)) as http:
        response = http.get("/api/search", params={"query": "x", "category": "spaceship"})
    assert response.status_code == 422
    body = response.json()
    assert "spaceship" in body["error"]
    assert "headphones" in body["valid_categories"]


def test_validation_failures_use_the_same_error_envelope(products):
    with client(make_catalog(products)) as http:
        too_many = http.get("/api/search", params={"query": "x", "k": 11})
        blank = http.get("/api/search", params={"query": ""})
    for response in (too_many, blank):
        assert response.status_code == 422
        body = response.json()
        assert body["error"] == "invalid request"
        assert body["problems"][0]["field"].startswith("query")


def test_product_detail_and_missing_product(products):
    with client(make_catalog(products)) as http:
        found = http.get("/api/products/sony-wh-1000xm5")
        missing = http.get("/api/products/ghost")
    assert found.status_code == 200
    assert found.json()["brand"] == "Sony"
    assert missing.status_code == 404
    assert missing.json()["error"].startswith("no product with id")
    assert "hint" in missing.json()


def test_compare_reports_what_was_missing(products):
    with client(make_catalog(products)) as http:
        response = http.post(
            "/api/compare",
            json={"product_ids": ["sony-wh-1000xm5", "ghost"]},
        )
    assert response.status_code == 200
    body = response.json()
    assert [p["id"] for p in body["products"]] == ["sony-wh-1000xm5"]
    assert body["missing"] == ["ghost"]


def test_compare_with_no_known_ids_is_a_404(products):
    with client(make_catalog(products)) as http:
        response = http.post("/api/compare", json={"product_ids": ["ghost"]})
    assert response.status_code == 404
    assert "none of those ids exist" in response.json()["error"]


def test_categories_include_counts_and_ranges(products):
    with client(make_catalog(products)) as http:
        body = http.get("/api/categories").json()
    names = [c["category"] for c in body["categories"]]
    assert names == ["headphones", "monitor"]
    assert body["categories"][0]["price_range_usd"] == [349.99, 349.99]


def test_bearer_auth_is_enforced_only_when_a_token_is_configured(products, monkeypatch):
    monkeypatch.setenv("CATALOG_API_TOKEN", "s3cret")
    with client(make_catalog(products)) as http:
        anonymous = http.get("/api/categories")
        wrong = http.get("/api/categories", headers={"Authorization": "Bearer nope"})
        right = http.get("/api/categories", headers={"Authorization": "Bearer s3cret"})
        health = http.get("/healthz")
    assert anonymous.status_code == 401
    assert anonymous.headers["www-authenticate"] == "Bearer"
    assert wrong.status_code == 401
    assert right.status_code == 200
    assert health.status_code == 200  # health checks have to work without a token


def test_rate_limit_answers_429_with_retry_after(products):
    limits = dataclasses.replace(
        RateLimits(),
        search_per_ip_hour=1,
        search_per_ip_day=0,
        search_global_minute=0,
        search_global_hour=0,
        search_global_day=0,
    )
    with client(make_catalog(products, RateLimiter(limits))) as http:
        first = http.get("/api/search", params={"query": "headphones"})
        second = http.get("/api/search", params={"query": "headphones"})
    assert first.status_code == 200
    assert second.status_code == 429
    assert int(second.headers["retry-after"]) > 0
    assert "per visitor" in second.json()["error"]


def test_openapi_documents_every_route(products):
    with client(make_catalog(products)) as http:
        paths = http.get("/openapi.json").json()["paths"]
    assert set(paths) == {
        "/healthz",
        "/api/search",
        "/api/products/{product_id}",
        "/api/compare",
        "/api/categories",
    }
