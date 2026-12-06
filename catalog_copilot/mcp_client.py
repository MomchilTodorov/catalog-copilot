"""MCP client: list or call the catalogue tools over stdio or Streamable HTTP.

    python -m catalog_copilot.mcp_client --list
    python -m catalog_copilot.mcp_client get_product --arg product_id=sony-wh-1000xm5
    python -m catalog_copilot.mcp_client --url http://127.0.0.1:8765/mcp --list

The same `ClientSession` code paths are imported by the tests, so the CLI is not
a separate implementation that can drift from what is verified.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult, TextContent, Tool

from .config import ROOT

MCP_URL = "http://127.0.0.1:8765/mcp"


@asynccontextmanager
async def stdio_session(
    *,
    command: str | None = None,
    args: list[str] | None = None,
    env: dict[str, str] | None = None,
    quiet: bool = False,
) -> AsyncIterator[ClientSession]:
    """Start a local server and speak MCP to it over stdin/stdout."""
    process_env = os.environ.copy()
    if env:
        process_env.update(env)
    params = StdioServerParameters(
        command=command or sys.executable,
        args=args or ["-m", "catalog_copilot.mcp_server"],
        cwd=str(ROOT),
        env=process_env,
    )
    # FastMCP logs each request to stderr; a verification report should stay
    # readable, so callers can route that log to the null device. subprocess
    # needs a real file descriptor, so StringIO is not enough.
    errlog = open(os.devnull, "w") if quiet else None
    client = stdio_client(params, errlog=errlog) if errlog else stdio_client(params)
    try:
        async with client as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session
    finally:
        if errlog is not None:
            errlog.close()


@asynccontextmanager
async def http_session(url: str = MCP_URL) -> AsyncIterator[ClientSession]:
    """Speak Streamable HTTP to an already-running server."""
    async with streamable_http_client(url) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


async def list_tools(session: ClientSession) -> list[Tool]:
    result = await session.list_tools()
    return result.tools


async def call_tool(
    session: ClientSession, name: str, arguments: dict[str, Any] | None = None
) -> CallToolResult:
    return await session.call_tool(name, arguments or {})


def render_result(result: CallToolResult) -> str:
    if result.structuredContent is not None:
        return json.dumps(result.structuredContent, indent=2, ensure_ascii=False)
    text = "\n".join(
        block.text for block in result.content if isinstance(block, TextContent)
    )
    return text or "(no content)"


def render_tools(tools: list[Tool]) -> str:
    lines = [f"{'tool':<20}description", "-" * 78]
    for tool in tools:
        lines.append(f"{tool.name:<20}{(tool.description or '').splitlines()[0]}")
    return "\n".join(lines)


def parse_arguments(args_json: str, pairs: list[str]) -> dict[str, Any]:
    """Merge a JSON object with repeatable `key=value` pairs.

    `--args` is exact but painful to quote in PowerShell; `--arg key=value`
    keeps the common case readable. Values that parse as JSON become numbers,
    booleans or arrays; everything else stays a string.
    """
    try:
        arguments = json.loads(args_json or "{}")
    except json.JSONDecodeError as exc:
        raise ValueError(f"--args is not valid JSON: {exc}") from exc
    if not isinstance(arguments, dict):
        raise ValueError("--args must be a JSON object")
    for pair in pairs:
        key, separator, value = pair.partition("=")
        if not separator or not key.strip():
            raise ValueError(f"--arg must look like key=value, got {pair!r}")
        try:
            arguments[key.strip()] = json.loads(value)
        except json.JSONDecodeError:
            arguments[key.strip()] = value
    return arguments


async def _run(args: argparse.Namespace) -> int:
    session_context = http_session(args.url) if args.url else stdio_session()
    async with session_context as session:
        if args.list:
            print(render_tools(await list_tools(session)))
            return 0
        if not args.tool:
            print("error: give a tool name or use --list", file=sys.stderr)
            return 2
        try:
            arguments = parse_arguments(args.args, args.arg)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        result = await call_tool(session, args.tool, arguments)
        print(render_result(result))
        return 1 if result.isError else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="catalog-mcp-client", description="Call a Catalog Copilot MCP server"
    )
    parser.add_argument("tool", nargs="?", help="Tool name to call")
    parser.add_argument("--args", default="{}", help="JSON object of tool arguments")
    parser.add_argument(
        "--arg",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Repeatable shorthand; values parse as JSON when possible",
    )
    parser.add_argument("--list", action="store_true", help="List the server's tools")
    parser.add_argument(
        "--url",
        default=None,
        help="Streamable HTTP endpoint (default: launch the server over stdio)",
    )
    args = parser.parse_args(argv)
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
