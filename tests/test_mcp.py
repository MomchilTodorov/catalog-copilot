"""MCP boundary: tool discovery, delegation, permissions, and both transports.

The in-process tests pin the server's contract. The transport tests launch the
real stdio and HTTP servers, so a regression in startup or framing is visible
without a manual demo.
"""

from __future__ import annotations

import asyncio
import os
import socket
import subprocess
import sys
import time

import pytest
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import TextContent

from catalog_copilot.config import ROOT
from catalog_copilot.mcp_client import (
    call_tool,
    http_session,
    list_tools,
    parse_arguments,
    stdio_session,
)
from catalog_copilot.mcp_host import MCPToolbox
from catalog_copilot.mcp_server import build_server, parse_allow
from catalog_copilot.schemas import Product
from catalog_copilot.store import Hit, product_record
from catalog_copilot.tools import CatalogTools


class StubRetriever:
    def __init__(self, products: list[Product]):
        self.products = products

    async def search(self, query, k=5, *, category=None, max_price=None, vector=None):
        return [Hit(product_record(p), 1.0) for p in self.products[:k]]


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
    return CatalogTools(StubRetriever(products), products)


async def test_server_lists_the_four_tools(tools):
    server = build_server(tools)
    listed = await server.list_tools()
    assert {tool.name for tool in listed} == {
        "search_catalog",
        "get_product",
        "compare_products",
        "list_categories",
    }
    assert all(tool.description for tool in listed)


async def test_server_delegates_and_keeps_errors_as_values(tools):
    server = build_server(tools)

    found, structured = await server.call_tool(
        "get_product", {"product_id": "sony-wh-1000xm5"}
    )
    assert structured["brand"] == "Sony"

    _, missing = await server.call_tool("get_product", {"product_id": "ghost"})
    assert "error" in missing


async def test_permission_gate_denies_before_the_handler_runs(tools):
    server = build_server(tools, allow={"get_product"})

    with pytest.raises(ToolError, match="not permitted"):
        await server.call_tool(
            "compare_products", {"product_ids": ["sony-wh-1000xm5"]}
        )


async def test_permission_gate_hides_tools_from_discovery(tools):
    server = build_server(tools, allow={"get_product"})

    listed = await server.list_tools()

    assert {tool.name for tool in listed} == {"get_product"}


def test_allow_list_parsing():
    known = {"search_catalog", "get_product"}
    assert parse_allow(None, known) == known
    assert parse_allow(" get_product ", known) == {"get_product"}
    with pytest.raises(ValueError, match="unknown tool"):
        parse_allow("get_product,delete_everything", known)


def test_client_arguments_merge_json_and_pairs():
    merged = parse_arguments(
        '{"k": 1}', ["query=noise cancelling", "max_price=400", "k=2"]
    )
    assert merged == {"k": 2, "query": "noise cancelling", "max_price": 400}

    with pytest.raises(ValueError, match="key=value"):
        parse_arguments("{}", ["query"])
    with pytest.raises(ValueError, match="JSON object"):
        parse_arguments("[1, 2]", [])


def _text(result) -> str:
    return "\n".join(
        block.text for block in result.content if isinstance(block, TextContent)
    )


async def test_stdio_client_round_trip_and_permission_denial():
    async with stdio_session(
        args=[
            "-m",
            "catalog_copilot.mcp_server",
            "--allow",
            "search_catalog,get_product",
        ],
        env={"CATALOG_OFFLINE": "1"},
    ) as session:
        listed = await list_tools(session)
        assert {tool.name for tool in listed} == {"search_catalog", "get_product"}

        found = await call_tool(
            session, "get_product", {"product_id": "sony-wh-1000xm5"}
        )
        assert not found.isError
        assert found.structuredContent["brand"] == "Sony"

        denied = await call_tool(
            session,
            "compare_products",
            {"product_ids": ["sony-wh-1000xm5", "dell-ultrasharp-27"]},
        )
        assert denied.isError
        assert "not permitted" in _text(denied)


async def test_toolbox_adapter_discovers_and_calls_tools():
    async with stdio_session(
        args=["-m", "catalog_copilot.mcp_server", "--allow", "get_product"],
        env={"CATALOG_OFFLINE": "1"},
        quiet=True,
    ) as session:
        toolbox = await MCPToolbox.connect(session)

        assert [spec.name for spec in toolbox.specs()] == ["get_product"]
        found = await toolbox.call("get_product", {"product_id": "sony-wh-1000xm5"})
        assert found["brand"] == "Sony"

        missing = await toolbox.call("get_product", {"product_id": "ghost"})
        assert "error" in missing

        denied = await toolbox.call(
            "compare_products", {"product_ids": ["sony-wh-1000xm5"]}
        )
        assert "not permitted" in denied["error"]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_for_http(port: int, process: subprocess.Popen, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise AssertionError(f"MCP server exited early: {process.stderr.read()}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5) as sock:
                sock.sendall(
                    b"GET /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                    b"Connection: close\r\n\r\n"
                )
                if sock.recv(1):
                    return
        except OSError:
            time.sleep(0.2)
    raise AssertionError("MCP HTTP server did not start in time")


async def test_http_client_round_trip():
    port = _free_port()
    env = os.environ.copy()
    env["CATALOG_OFFLINE"] = "1"
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "catalog_copilot.mcp_server",
            "--transport",
            "http",
            "--port",
            str(port),
        ],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        await asyncio.to_thread(_wait_for_http, port, process)
        async with http_session(f"http://127.0.0.1:{port}/mcp") as session:
            listed = await list_tools(session)
            assert len(listed) == 4

            categories = await call_tool(session, "list_categories")
            assert not categories.isError
            assert categories.structuredContent["categories"]
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
