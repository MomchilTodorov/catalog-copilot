"""A tool-calling agent, deliberately without a framework.

The loop is small enough to read in one sitting:

    model -> tool call -> result -> model -> ... -> answer

LangGraph and CrewAI come later (M6/M7). Building the loop by hand first is the
point: when a framework misbehaves you need to know what it is doing, and a
hand-written loop makes every state transition visible.

Two failure modes are handled explicitly because they are the ones that bite:

- **Step limit.** A model that keeps calling tools must be stopped, and the
  partial answer must say so rather than pretend.
- **Unknown tool / bad arguments.** Returned to the model as data, not raised,
  so it can correct itself in the next turn.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from .llm import LLMError, to_gemini_schema
from .net import post_with_retry
from .tools import CatalogTools, ToolSpec

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
progress_reporter: ContextVar[Callable[[str], None] | None] = ContextVar(
    "progress_reporter", default=None
)
TOOL_PROGRESS = {
    "search_catalog": "Searching the catalogue…",
    "get_product": "Looking up product details…",
    "compare_products": "Comparing catalogue products…",
    "list_categories": "Checking catalogue categories…",
}


def report_progress(message: str) -> None:
    reporter = progress_reporter.get()
    if reporter is not None:
        reporter(message)

SYSTEM = """You are Catalog Copilot, a shopping assistant for a 103-product catalogue.

Rules:
- Never invent a product, price, or specification. Everything you recommend must
  come from a tool result in this conversation.
- Call `search_catalog` before recommending anything. If the request is vague,
  call `list_categories` first, or ask one clarifying question.
- Use `get_product` when the shopper asks for detail, and `compare_products`
  when they ask which of several options is better.
- Recommend at most three products. Give the name, price and one reason each.
- If the tools return nothing suitable, say so plainly and suggest a broader query.
- Prices are USD. Be concise: a short paragraph plus a list, not an essay.
"""


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: dict[str, Any]
    # Gemini 3 attaches an opaque signature to each functionCall and rejects the
    # follow-up turn if it is not echoed back verbatim.
    thought_signature: str | None = None


@dataclass
class AssistantTurn:
    text: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    # Provider-reported usage for this turn, normalised to prompt/output/total.
    usage: dict[str, int] | None = None


@dataclass
class Step:
    tool: str
    args: dict[str, Any]
    result: Any


def add_usage(total: dict[str, int], usage: dict[str, int] | None) -> dict[str, int]:
    """Add one turn's token counts into a running total."""
    for key, value in (usage or {}).items():
        total[key] = total.get(key, 0) + value
    return total


@dataclass
class AgentRun:
    answer: str
    steps: list[Step]
    messages: list[dict[str, Any]]
    truncated: bool = False
    usage: dict[str, int] = field(default_factory=dict)

    @property
    def cited_ids(self) -> list[str]:
        """Product ids that actually passed through a tool."""
        seen: list[str] = []
        for step in self.steps:
            for item in _iter_items(step.result):
                product_id = item.get("product_id") or item.get("id")
                if product_id and product_id not in seen:
                    seen.append(product_id)
        return seen


def _iter_items(result: Any):
    if isinstance(result, dict):
        for key in ("results", "products"):
            for item in result.get(key, []) or []:
                if isinstance(item, dict):
                    yield item


class ToolLLM(Protocol):
    async def turn(
        self, *, system: str, messages: list[dict[str, Any]], tools: list[ToolSpec]
    ) -> AssistantTurn: ...


# --------------------------------------------------------------------------- #
# Gemini function calling
# --------------------------------------------------------------------------- #


def to_gemini_contents(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate the neutral message list into Gemini's `contents` shape.

    Gemini has no "tool" role: a function response is a *user* turn whose part
    is `functionResponse`. Getting this wrong produces a 400 that names nothing.
    Gemini 3 also requires the `thoughtSignature` from the model's functionCall
    to be echoed back on the same part, or it rejects the next request.
    """
    contents: list[dict[str, Any]] = []
    for message in messages:
        role = message["role"]
        if role == "user":
            contents.append({"role": "user", "parts": [{"text": message["text"]}]})
        elif role == "assistant":
            parts: list[dict[str, Any]] = []
            if message.get("text"):
                parts.append({"text": message["text"]})
            for call in message.get("tool_calls", []):
                part: dict[str, Any] = {"functionCall": {"name": call.name, "args": call.args}}
                if getattr(call, "thought_signature", None):
                    part["thoughtSignature"] = call.thought_signature
                parts.append(part)
            contents.append({"role": "model", "parts": parts})
        elif role == "tool":
            contents.append(
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": message["name"],
                                "response": {"result": message["result"]},
                            }
                        }
                    ],
                }
            )
    return contents


class GeminiToolLLM:
    def __init__(self, api_key: str, model: str = "gemini-2.5-flash", timeout: float = 90.0):
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    async def turn(
        self, *, system: str, messages: list[dict[str, Any]], tools: list[ToolSpec]
    ) -> AssistantTurn:
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": to_gemini_contents(messages),
            "tools": [
                {
                    "functionDeclarations": [
                        {
                            "name": spec.name,
                            "description": spec.description,
                            "parameters": to_gemini_schema(spec.parameters),
                        }
                        for spec in tools
                    ]
                }
            ],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 2048},
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await post_with_retry(
                client,
                GEMINI_URL.format(model=self.model),
                params={"key": self.api_key},
                json=payload,
            )
        if resp.status_code >= 400:
            raise LLMError(f"Gemini {resp.status_code}: {resp.text[:500]}")

        data = resp.json()
        try:
            candidate = data["candidates"][0]
            parts = candidate["content"]["parts"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Gemini returned no content: {resp.text[:500]}") from exc

        if candidate.get("finishReason") == "MALFORMED_FUNCTION_CALL":
            raise LLMError("Gemini produced a malformed function call")

        texts, calls = [], []
        for part in parts:
            if "text" in part:
                texts.append(part["text"])
            if "functionCall" in part:
                call = part["functionCall"]
                calls.append(
                    ToolCall(
                        name=call["name"],
                        args=call.get("args") or {},
                        thought_signature=part.get("thoughtSignature"),
                    )
                )
        raw_usage = data.get("usageMetadata") or {}
        usage = (
            {
                "prompt_tokens": int(raw_usage.get("promptTokenCount", 0)),
                "output_tokens": int(raw_usage.get("candidatesTokenCount", 0)),
                "total_tokens": int(raw_usage.get("totalTokenCount", 0)),
            }
            if raw_usage
            else None
        )
        return AssistantTurn(
            text="\n".join(t for t in texts if t).strip() or None,
            tool_calls=calls,
            usage=usage,
        )


class ScriptedToolLLM:
    """Test double: replays prepared turns and records what it was sent."""

    def __init__(self, turns: list[AssistantTurn]):
        self._turns = list(turns)
        self.calls: list[list[dict[str, Any]]] = []
        self.seen_tools: list[list[str]] = []
        self.seen_system: list[str] = []

    async def turn(self, *, system, messages, tools):
        self.calls.append([dict(m) for m in messages])
        self.seen_tools.append([tool.name for tool in tools])
        self.seen_system.append(system)
        return self._turns.pop(0) if len(self._turns) > 1 else self._turns[0]


# --------------------------------------------------------------------------- #
# The loop
# --------------------------------------------------------------------------- #


class Agent:
    def __init__(
        self,
        llm: ToolLLM,
        tools: CatalogTools,
        max_steps: int = 6,
        *,
        system: str = SYSTEM,
        tool_names: list[str] | None = None,
    ):
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps
        self.system = system
        self.tool_names = tool_names
        self._specs = [s for s in tools.specs() if tool_names is None or s.name in tool_names]

    async def run(self, question: str) -> AgentRun:
        messages: list[dict[str, Any]] = [{"role": "user", "text": question}]
        steps: list[Step] = []
        usage: dict[str, int] = {}
        allowed = {spec.name for spec in self._specs}

        for index in range(self.max_steps):
            report_progress(
                "Gemini is reviewing catalogue results…" if index else "Asking Gemini…"
            )
            turn = await self.llm.turn(system=self.system, messages=messages, tools=self._specs)
            add_usage(usage, turn.usage)

            if not turn.tool_calls:
                answer = turn.text or "I could not find an answer in the catalogue."
                messages.append({"role": "assistant", "text": answer})
                return AgentRun(answer=answer, steps=steps, messages=messages, usage=usage)

            messages.append(
                {"role": "assistant", "text": turn.text, "tool_calls": turn.tool_calls}
            )
            for call in turn.tool_calls:
                if call.name not in allowed:
                    result = {
                        "error": f"tool {call.name!r} is not available on this route",
                        "available_tools": sorted(allowed),
                    }
                else:
                    report_progress(TOOL_PROGRESS.get(call.name, "Running a catalogue tool…"))
                    result = await self.tools.call(call.name, call.args)
                steps.append(Step(tool=call.name, args=call.args, result=result))
                messages.append({"role": "tool", "name": call.name, "result": result})

        return AgentRun(
            answer=(
                "I stopped after "
                f"{self.max_steps} tool steps without a final answer. "
                "Here is what I found so far; try narrowing the request."
            ),
            steps=steps,
            messages=messages,
            truncated=True,
            usage=usage,
        )


def format_trace(run: AgentRun) -> str:
    lines = []
    for index, step in enumerate(run.steps, start=1):
        args = json.dumps(step.args, ensure_ascii=False)
        args = args if len(args) <= 120 else args[:119] + "…"
        preview = json.dumps(step.result, ensure_ascii=False)
        preview = preview if len(preview) <= 200 else preview[:199] + "…"
        lines.append(f"{index}. {step.tool}({args}) -> {preview}")
    if not lines:
        lines.append("(no tool calls)")
    return "\n".join(lines)


def format_usage(usage: dict[str, int] | None) -> str:
    if not usage:
        return "tokens: not reported"
    return (
        f"tokens: {usage.get('prompt_tokens', 0):,} in / "
        f"{usage.get('output_tokens', 0):,} out / "
        f"{usage.get('total_tokens', 0):,} total"
    )


def get_tool_llm(settings) -> ToolLLM:
    if settings.offline:
        raise LLMError("Tool calling needs a model. Unset CATALOG_OFFLINE and add GEMINI_API_KEY.")
    if not settings.api_key:
        raise LLMError("No API key found. Put GEMINI_API_KEY=... in .env.")
    if settings.provider == "openrouter":
        raise LLMError("Tool calling is implemented for Gemini only; set CATALOG_PROVIDER=gemini.")
    return GeminiToolLLM(settings.api_key, settings.llm_model)
