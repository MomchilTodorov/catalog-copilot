"""An agent toolbox backed by a live MCP session.

`Agent` only needs two things from its toolbox: a synchronous `specs()` list and
an async `call(name, arguments)`. This adapter satisfies both over MCP, so the
model loop does not know whether the tools are in-process or on the other side
of a subprocess.

    specs = list_tools() -> ToolSpec(name, description, inputSchema)
    call  = call_tool()  -> structuredContent, or text parsed as JSON

Discovery happens once. Errors stay values, matching `CatalogTools`: a domain
error comes back as `{"error": ...}` and the model can recover.
"""

from __future__ import annotations

import json
from typing import Any

from mcp import ClientSession
from mcp.types import TextContent

from .tools import ToolSpec


async def _not_used(*_: Any, **__: Any) -> Any:
    raise RuntimeError("MCP tools are dispatched through MCPToolbox.call")


def _text(result: Any) -> str:
    return "\n".join(
        block.text for block in result.content if isinstance(block, TextContent)
    )


class MCPToolbox:
    def __init__(self, session: ClientSession, specs: list[ToolSpec]):
        self.session = session
        self._specs = specs

    @classmethod
    async def connect(cls, session: ClientSession) -> "MCPToolbox":
        listed = await session.list_tools()
        specs = [
            ToolSpec(
                name=tool.name,
                description=tool.description or "",
                parameters=tool.inputSchema,
                handler=_not_used,
            )
            for tool in listed.tools
        ]
        return cls(session, specs)

    def specs(self) -> list[ToolSpec]:
        return list(self._specs)

    async def call(
        self, name: str, arguments: dict[str, Any] | None
    ) -> Any:
        result = await self.session.call_tool(name, arguments or {})
        text = _text(result)
        if result.isError:
            return {"error": text or f"tool {name!r} failed"}
        if result.structuredContent is not None:
            return result.structuredContent
        if not text:
            return {"error": f"tool {name!r} returned no content"}
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"text": text}
