"""MCP server: the four catalogue tools over stdio or Streamable HTTP.

The tool surface is the same one the agent uses; this module is a transport
boundary, not a second implementation. Two things are added at the boundary:

- **A permission gate.** `--allow` (or `CATALOG_MCP_ALLOW`) names the tools this
  server exposes. A call to anything else fails with a protocol error, which is
  what a client should see when it lacks a scope -- not a made-up product.
- **MCP schemas.** FastMCP derives them from the function signatures and
  docstrings, so a host can discover the tools without reading our Python.

Run it:

    python -m catalog_copilot.mcp_server                  # stdio
    python -m catalog_copilot.mcp_server --transport http --port 8765
    python -m catalog_copilot.mcp_server --allow search_catalog,get_product
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import Tool as MCPTool

from .catalog import load_products
from .config import ROOT, Settings
from .embed import get_embedder
from .index import build_store
from .retrieve import DenseRetriever
from .tools import CatalogTools

SERVER_NAME = "catalog-copilot"
INSTRUCTIONS = (
    "Read-only product catalogue tools. Search before answering, cite product "
    "ids, and never invent a price that is not in a tool result."
)


def default_products_path() -> Path:
    processed = ROOT / "data/processed/products.json"
    return processed if processed.exists() else ROOT / "data/reference/products.json"


def parse_allow(raw: str | None, known: set[str]) -> set[str]:
    """Turn `a,b` into a validated set. Empty or missing means all tools."""
    if raw is None or not raw.strip():
        return set(known)
    allowed = {part.strip() for part in raw.split(",") if part.strip()}
    unknown = allowed - known
    if unknown:
        raise ValueError(
            f"unknown tool(s) in allow-list: {', '.join(sorted(unknown))}; "
            f"known: {', '.join(sorted(known))}"
        )
    return allowed


class ScopedFastMCP(FastMCP):
    """FastMCP that advertises only the tools this server allows.

    Calls to a hidden tool still reach the permission gate, so the client gets a
    clear "not permitted" error instead of a misleading unknown-tool error.
    """

    def __init__(self, *args: Any, allowed: set[str], **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.allowed = set(allowed)

    async def list_tools(self) -> list[MCPTool]:
        return [tool for tool in await super().list_tools() if tool.name in self.allowed]


def build_server(
    tools: CatalogTools,
    *,
    allow: set[str] | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> FastMCP:
    known = {spec.name for spec in tools.specs()}
    allowed = set(known) if allow is None else set(allow)
    unknown = allowed - known
    if unknown:
        raise ValueError(f"unknown tools: {', '.join(sorted(unknown))}")

    server = ScopedFastMCP(
        SERVER_NAME,
        instructions=INSTRUCTIONS,
        host=host,
        port=port,
        allowed=allowed,
    )

    def gate(name: str) -> None:
        if name not in allowed:
            raise ToolError(
                f"tool {name!r} is not permitted on this server; "
                f"allowed: {', '.join(sorted(allowed)) or 'none'}"
            )

    @server.tool()
    async def search_catalog(
        query: str,
        category: str | None = None,
        max_price: float | None = None,
        k: int = 5,
    ) -> dict[str, Any]:
        """Semantic search over the product catalogue. Use this first for any
        shopping request. Returns product ids, names, categories, prices and a
        one-line summary, best match first."""
        gate("search_catalog")
        arguments: dict[str, Any] = {"query": query, "k": k}
        if category:
            arguments["category"] = category
        if max_price is not None:
            arguments["max_price"] = max_price
        return await tools.call("search_catalog", arguments)

    @server.tool()
    async def get_product(product_id: str) -> dict[str, Any]:
        """Fetch the full record for one product by id: features, attributes and
        use cases. Use after search_catalog when the shopper asks for detail."""
        gate("get_product")
        return await tools.call("get_product", {"product_id": product_id})

    @server.tool()
    async def compare_products(product_ids: list[str]) -> dict[str, Any]:
        """Compare two to four products side by side on their attributes, price
        and features. Use when the shopper asks which of several options is
        better."""
        gate("compare_products")
        return await tools.call("compare_products", {"product_ids": product_ids})

    @server.tool()
    async def list_categories() -> dict[str, Any]:
        """List the catalogue's categories with product counts and price ranges.
        Use when the request is vague or when you need a valid category value."""
        gate("list_categories")
        return await tools.call("list_categories", {})

    return server


def load_tools(settings: Settings, products_path: Path | None = None) -> CatalogTools:
    products = load_products(products_path or default_products_path())
    embedder = get_embedder(settings)
    store = asyncio.run(build_store(products, embedder))
    return CatalogTools(DenseRetriever(store, embedder), products)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="catalog-mcp", description="Serve the catalogue tools over MCP"
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "http"],
        default="stdio",
        help="stdio for a local host; http for Streamable HTTP",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--allow",
        default=os.environ.get("CATALOG_MCP_ALLOW"),
        help="Comma-separated tool names to expose (default: all four)",
    )
    parser.add_argument("--products", default=None)
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    tools = load_tools(settings, Path(args.products) if args.products else None)
    known = {spec.name for spec in tools.specs()}
    try:
        allowed = parse_allow(args.allow, known)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    server = build_server(tools, allow=allowed, host=args.host, port=args.port)
    if args.transport == "http":
        print(
            f"MCP streamable HTTP on http://{args.host}:{args.port}/mcp "
            f"(tools: {', '.join(sorted(allowed))})",
            file=sys.stderr,
        )
        server.run("streamable-http")
    else:
        print(
            f"MCP stdio ready (tools: {', '.join(sorted(allowed))})",
            file=sys.stderr,
        )
        server.run("stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
