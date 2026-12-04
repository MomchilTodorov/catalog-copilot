"""Tools the agent is allowed to call.

The interesting part of a tool-calling agent is not the loop -- it is the tool
surface. The model sees only `name`, `description` and a JSON schema, so those
three things are the entire API documentation. Two rules shape this file:

1. **Return data, not prose.** The model composes the answer; tools return
   facts. A tool that returns a sentence is a tool that has opinions.
2. **Errors are values.** An unknown product id comes back as `{"error": ...}`
   so the model can recover. Only bugs raise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from .retrieve import Retriever
from .schemas import Product


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Awaitable[Any]]


def _clip(text: str, limit: int = 220) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


class CatalogTools:
    def __init__(self, retriever: Retriever, products: list[Product]):
        self.retriever = retriever
        self.products = {p.id: p for p in products}
        self.categories = sorted({p.category.value for p in products})

    # -- handlers ---------------------------------------------------------- #

    async def search_catalog(
        self,
        query: str,
        category: str | None = None,
        max_price: float | None = None,
        k: int = 5,
    ) -> Any:
        if not isinstance(query, str) or not query.strip():
            return {"error": "query must be a non-empty string"}
        if category is not None and category not in self.categories:
            return {
                "error": f"unknown category {category!r}",
                "valid_categories": self.categories,
            }
        if max_price is not None and max_price <= 0:
            return {"error": "max_price must be positive"}
        k = max(1, min(int(k), 10))

        hits = await self.retriever.search(
            query, k=k, category=category, max_price=max_price
        )
        if not hits:
            return {"results": [], "note": "no products matched; try a broader query"}
        results = []
        for hit in hits:
            product = self.products.get(hit.record.id)
            results.append(
                {
                    "id": hit.record.id,
                    "source_id": hit.record.metadata["source_id"],
                    "name": hit.record.metadata["name"],
                    "category": hit.record.metadata["category"],
                    "price_usd": hit.record.metadata["price_usd"],
                    "summary": _clip(product.summary) if product else "",
                    "score": round(hit.score, 3),
                }
            )
        return {"results": results}

    async def get_product(self, product_id: str) -> Any:
        product = self.products.get(product_id)
        if product is None:
            return {
                "error": f"no product with id {product_id!r}",
                "hint": "ids look like 'sony-wh-1000xm5'; use search_catalog first",
            }
        return {
            "id": product.id,
            "name": product.name,
            "brand": product.brand,
            "category": product.category.value,
            "price_usd": product.price_usd,
            "summary": product.summary,
            "features": product.features,
            "attributes": product.attributes,
            "use_cases": product.use_cases,
        }

    async def compare_products(self, product_ids: list[str]) -> Any:
        if not product_ids:
            return {"error": "product_ids must not be empty"}
        found = [self.products[i] for i in product_ids if i in self.products]
        missing = [i for i in product_ids if i not in self.products]
        if not found:
            return {"error": "none of those ids exist", "missing": missing}

        keys = sorted({key for p in found for key in p.attributes})
        return {
            "products": [
                {
                    "id": p.id,
                    "name": p.name,
                    "price_usd": p.price_usd,
                    "attributes": {key: p.attributes.get(key, "—") for key in keys},
                    "features": p.features,
                }
                for p in found
            ],
            "missing": missing,
        }

    async def list_categories(self) -> Any:
        counts: dict[str, list[float]] = {}
        for product in self.products.values():
            counts.setdefault(product.category.value, []).append(product.price_usd)
        return {
            "categories": [
                {
                    "category": name,
                    "products": len(prices),
                    "price_range_usd": [min(prices), max(prices)],
                }
                for name, prices in sorted(counts.items())
            ]
        }

    # -- registry ---------------------------------------------------------- #

    def specs(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="search_catalog",
                description=(
                    "Semantic search over the product catalogue. Use this first for any "
                    "shopping request. Returns product ids, names, categories, prices and "
                    "a one-line summary, best match first."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "What the shopper wants, in their own words.",
                        },
                        "category": {
                            "type": "string",
                            "description": "Optional category filter. Use list_categories to see valid values.",
                        },
                        "max_price": {
                            "type": "number",
                            "description": "Optional price ceiling in USD.",
                        },
                        "k": {
                            "type": "integer",
                            "description": "How many results to return, 1-10. Default 5.",
                        },
                    },
                    "required": ["query"],
                },
                handler=self.search_catalog,
            ),
            ToolSpec(
                name="get_product",
                description=(
                    "Fetch the full record for one product by id: features, attributes "
                    "and use cases. Use after search_catalog when the shopper asks for detail."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "product_id": {
                            "type": "string",
                            "description": "Product id as returned by search_catalog.",
                        }
                    },
                    "required": ["product_id"],
                },
                handler=self.get_product,
            ),
            ToolSpec(
                name="compare_products",
                description=(
                    "Compare two to four products side by side on their attributes and "
                    "price. Use when the shopper asks which of several options is better."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "product_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Two to four product ids from search_catalog.",
                        }
                    },
                    "required": ["product_ids"],
                },
                handler=self.compare_products,
            ),
            ToolSpec(
                name="list_categories",
                description=(
                    "List the catalogue's categories with product counts and price ranges. "
                    "Use when the request is vague or when you need a valid category value."
                ),
                parameters={"type": "object", "properties": {}},
                handler=self.list_categories,
            ),
        ]

    async def call(self, name: str, arguments: dict[str, Any] | None) -> Any:
        spec = next((s for s in self.specs() if s.name == name), None)
        if spec is None:
            return {
                "error": f"unknown tool {name!r}",
                "available_tools": [s.name for s in self.specs()],
            }
        try:
            return await spec.handler(**(arguments or {}))
        except TypeError as exc:
            return {"error": f"bad arguments for {name}: {exc}"}
