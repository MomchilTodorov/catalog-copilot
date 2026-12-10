"""JSON HTTP surface for the catalogue.

Three clients already speak to the same tools: the Gradio demo, the MCP server,
and the CLI. This is the fourth, and it exists for clients that should not have
to speak MCP to ask a question -- an n8n node, a script, a Zapier step, whatever
the workflow tool of the month is.

Two design rules, both borrowed from `tools.py`:

1. **Same output shapes as the tools.** A search returns the same fields the
   model sees, so an integration built here keeps working if the caller later
   moves to MCP.
2. **Errors are machine-readable.** Every failure is `{"error": ...}` with a
   status code, never an HTML error page.

Run it:

    uvicorn catalog_copilot.server:app --host 0.0.0.0 --port 8000

The Gradio demo stays mounted at `/` so existing links keep working; the JSON
API lives under `/api/*`, and interactive docs at `/docs`.
"""

from __future__ import annotations

import os
import secrets
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import Depends, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .catalog import load_products
from .config import ROOT, RateLimits, Settings
from .embed import Embedder, get_embedder
from .index import build_store
from .ratelimit import RateLimiter, client_ip
from .retrieve import DenseRetriever, PgVectorRetriever, Retriever
from .schemas import Product
from .store import VectorStore
from .tools import CatalogTools

VERSION = "0.2.0"


# --------------------------------------------------------------------- models


class SearchHit(BaseModel):
    id: str
    source_id: str
    name: str
    category: str
    price_usd: float
    summary: str
    score: float


class SearchResponse(BaseModel):
    query: str
    results: list[SearchHit]
    note: str | None = None


class ProductDetail(BaseModel):
    id: str
    name: str
    brand: str
    category: str
    price_usd: float
    summary: str
    features: list[str]
    attributes: dict[str, str]
    use_cases: list[str]


class ComparedProduct(BaseModel):
    id: str
    name: str
    price_usd: float
    attributes: dict[str, str]
    features: list[str]


class CompareRequest(BaseModel):
    product_ids: list[str] = Field(min_length=1, max_length=4)


class CompareResponse(BaseModel):
    products: list[ComparedProduct]
    missing: list[str]


class CategoryInfo(BaseModel):
    category: str
    products: int
    price_range_usd: list[float]


class CategoriesResponse(BaseModel):
    categories: list[CategoryInfo]


class Health(BaseModel):
    status: str
    products: int
    backend: str
    offline: bool
    ui: bool
    version: str
    built_at: str


# ---------------------------------------------------------------------- state


@dataclass
class Catalog:
    """Everything the routes need, built once per process."""

    settings: Settings
    products: list[Product] = field(default_factory=list)
    store: VectorStore | None = None
    embedder: Embedder | None = None
    retriever: Retriever | None = None
    tools: CatalogTools | None = None
    limiter: RateLimiter = field(default_factory=RateLimiter)
    error: str | None = None
    built_at: str = ""

    @property
    def ready(self) -> bool:
        return self.tools is not None

    @property
    def backend(self) -> str:
        return "pgvector" if isinstance(self.retriever, PgVectorRetriever) else "dense"


async def build_catalog(settings: Settings, products_path: Path | None = None) -> Catalog:
    """Load the catalogue and index it. Failure is recorded, not raised.

    A process that dies at import time gives the host a 502 with no explanation.
    A process that starts degraded can say *why* on `/healthz`, which is the
    difference between a five-second diagnosis and a log hunt.
    """
    catalog = Catalog(settings=settings, limiter=RateLimiter(RateLimits.from_env()))
    try:
        path = products_path or ROOT / "data/processed/products.json"
        if not path.exists():
            path = ROOT / "data/reference/products.json"
        catalog.products = load_products(path)
        embedder = get_embedder(settings)
        store = await build_store(catalog.products, embedder)
        retriever: Retriever = DenseRetriever(store, embedder)
        if settings.pgvector_dsn:
            try:
                index = _pgvector_index(settings, embedder, store)
                retriever = PgVectorRetriever(index, embedder, len(store))
            except Exception:  # falling back to dense is better than not serving
                retriever = DenseRetriever(store, embedder)
        catalog.store = store
        catalog.embedder = embedder
        catalog.retriever = retriever
        catalog.tools = CatalogTools(retriever, catalog.products)
        catalog.built_at = _now()
    except Exception as exc:
        catalog.error = f"{type(exc).__name__}: {exc}"
    return catalog


def _pgvector_index(settings: Settings, embedder: Embedder, store: VectorStore):
    from .pgstore import PgVectorIndex

    index = PgVectorIndex.for_embedder(settings.pgvector_dsn, embedder)
    index.replace(store.records)
    return index


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _problem(status: int, message: str, **extra: Any) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": message, **extra})


# ----------------------------------------------------------------------- auth


def require_token(request: Request) -> None:
    """Optional bearer auth for the JSON API.

    The demo is public on purpose; an integration that writes into a client's
    store is not. Set `CATALOG_API_TOKEN` to require the header, leave it unset
    to keep the API open.
    """
    expected = os.getenv("CATALOG_API_TOKEN", "").strip()
    if not expected:
        return
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not secrets.compare_digest(token.strip(), expected):
        raise _HttpError(401, "missing or invalid bearer token", {"WWW-Authenticate": "Bearer"})


class _HttpError(Exception):
    def __init__(self, status: int, message: str, headers: dict[str, str] | None = None):
        self.status, self.message, self.headers = status, message, headers or {}


# ---------------------------------------------------------------------- routes


def create_app(
    *,
    catalog: Catalog | None = None,
    products_path: Path | None = None,
    mount_ui: bool | None = None,
) -> FastAPI:
    """Build the app. `catalog` lets tests inject a ready-made one."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if app.state.catalog is None:
            app.state.catalog = await build_catalog(Settings.from_env(), products_path)
        if app.state.mount_ui:
            _mount_ui(app)
        yield

    app = FastAPI(
        title="Catalog Copilot API",
        version=VERSION,
        summary="Semantic product search and catalogue tools over plain JSON.",
        lifespan=lifespan,
    )
    app.state.catalog = catalog
    app.state.mount_ui = (
        os.getenv("CATALOG_SERVE_UI", "1").strip().lower() not in {"0", "false", "no"}
        if mount_ui is None
        else mount_ui
    )

    @app.exception_handler(_HttpError)
    async def _http_error(_: Request, exc: _HttpError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status, content={"error": exc.message}, headers=exc.headers
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        """Same envelope as our own errors: `{"error": ..., "problems": [...]}`.

        A client should not have to know that one class of failure comes from
        pydantic and another from the catalogue -- both are "you asked wrong".
        """
        problems = [
            {"field": ".".join(str(part) for part in err.get("loc", ())), "message": err.get("msg", "")}
            for err in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"error": "invalid request", "problems": problems})

    def get(request: Request) -> Catalog:
        state: Catalog = request.app.state.catalog
        if not state.ready:
            raise _HttpError(503, state.error or "catalogue is still building")
        return state

    def limit(request: Request) -> None:
        state: Catalog = request.app.state.catalog
        decision = state.limiter.check(client_ip(request), "search")
        if not decision.allowed:
            raise _HttpError(429, decision.message, {"Retry-After": str(decision.retry_after)})

    @app.get("/healthz", response_model=Health, tags=["meta"])
    async def health(request: Request) -> Any:
        state: Catalog = request.app.state.catalog
        return Health(
            status="ok" if state.ready else "degraded",
            products=len(state.products),
            backend=state.backend,
            offline=state.settings.offline or not state.settings.api_key,
            ui=bool(state.ready and request.app.state.mount_ui),
            version=VERSION,
            built_at=state.built_at or "not built",
        )

    @app.get("/api/search", response_model=SearchResponse, tags=["catalogue"])
    async def search(
        request: Request,
        query: str = Query(min_length=1, max_length=300, description="What the shopper wants."),
        k: int = Query(5, ge=1, le=10, description="How many results to return."),
        category: str | None = Query(None, description="Optional category filter."),
        max_price: float | None = Query(None, gt=0, description="Price ceiling in USD."),
        _: None = Depends(require_token),
        __: None = Depends(limit),
    ) -> Any:
        state = get(request)
        result = await state.tools.search_catalog(  # type: ignore[union-attr]
            query=query, category=category, max_price=max_price, k=k
        )
        if "error" in result:
            status = 422 if "category" in result["error"] else 400
            return _problem(status, result["error"], **{k: v for k, v in result.items() if k != "error"})
        return SearchResponse(query=query, **result)

    @app.get("/api/products/{product_id}", response_model=ProductDetail, tags=["catalogue"])
    async def product(
        request: Request, product_id: str, _: None = Depends(require_token)
    ) -> Any:
        state = get(request)
        result = await state.tools.get_product(product_id)  # type: ignore[union-attr]
        if "error" in result:
            return _problem(404, result["error"], **{k: v for k, v in result.items() if k != "error"})
        return result

    @app.post("/api/compare", response_model=CompareResponse, tags=["catalogue"])
    async def compare(
        request: Request, body: CompareRequest, _: None = Depends(require_token)
    ) -> Any:
        state = get(request)
        result = await state.tools.compare_products(body.product_ids)  # type: ignore[union-attr]
        if "error" in result:
            return _problem(404, result["error"], **{k: v for k, v in result.items() if k != "error"})
        return result

    @app.get("/api/categories", response_model=CategoriesResponse, tags=["catalogue"])
    async def categories(request: Request, _: None = Depends(require_token)) -> Any:
        state = get(request)
        return await state.tools.list_categories()  # type: ignore[union-attr]

    return app


def _mount_ui(app: FastAPI) -> None:
    """Mount the existing Gradio demo at `/`, cheapest possible glue.

    Import is inside the function: `gradio` is heavy, and an API-only deployment
    (or a test run) should not pay for it.
    """
    try:
        import gradio as gr
    except Exception:
        return
    state: Catalog = app.state.catalog
    if not state.ready or state.store is None or state.embedder is None:
        return
    from .app import build_app as build_ui

    demo = build_ui(state.store, state.embedder, state.settings, state.products)
    gr.mount_gradio_app(app, demo, path="/")


app = create_app()


def main(argv: list[str] | None = None) -> int:
    """Run the API with uvicorn, honouring the same env vars as the demo."""
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(prog="catalog-api")
    parser.add_argument("--host", default=os.getenv("CATALOG_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args(argv)
    uvicorn.run(
        "catalog_copilot.server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
