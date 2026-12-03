"""Provider-agnostic structured completion.

Two real providers behind one tiny protocol, plus a mock for tests. The app
never imports a vendor SDK: everything is plain HTTP, so switching providers is
a config change rather than a refactor.
"""

from __future__ import annotations

import json
from typing import Any, Protocol

import httpx

from .config import Settings
from .net import post_with_retry

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


class LLMError(RuntimeError):
    """A provider failure worth showing to the user verbatim."""


class JsonLLM(Protocol):
    async def complete_json(
        self,
        *,
        system: str,
        prompt: str,
        schema: dict[str, Any],
        temperature: float = 0.0,
    ) -> dict[str, Any]: ...


# --------------------------------------------------------------------------- #
# Gemini schema conversion
# --------------------------------------------------------------------------- #

# Gemini accepts an OpenAPI-3 subset and rejects everything else. Pydantic emits
# $defs/$ref, titles, patterns and other validation keywords, so the schema has
# to be flattened before it is sent.
_ALLOWED_KEYS = {
    "type",
    "description",
    "enum",
    "items",
    "properties",
    "required",
    "nullable",
    "minItems",
    "maxItems",
}


def to_gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Flatten a pydantic JSON Schema into Gemini's responseSchema subset.

    Without this the API answers 400 with a message that does not name the
    offending keyword -- the least fun bug in this repository.
    """
    defs = schema.get("$defs", {})

    def resolve(node: dict[str, Any]) -> dict[str, Any]:
        if "$ref" in node:
            name = node["$ref"].rsplit("/", 1)[-1]
            return resolve(defs[name])

        # Optional[T] becomes {"anyOf": [T, {"type": "null"}]}
        if "anyOf" in node:
            branches = [b for b in node["anyOf"] if b.get("type") != "null"]
            merged = resolve(branches[0]) if branches else {"type": "string"}
            if len(branches) != len(node["anyOf"]):
                merged["nullable"] = True
            return merged

        out: dict[str, Any] = {}
        for key in ("type", "description", "enum", "minItems", "maxItems"):
            if key in node:
                out[key] = node[key]

        if "const" in node:
            out["enum"] = [node["const"]]

        if "properties" in node or node.get("type") == "object":
            out["type"] = "object"
            out["properties"] = {
                name: resolve(child) for name, child in node.get("properties", {}).items()
            }
            if node.get("required"):
                out["required"] = node["required"]

        if node.get("type") == "array":
            out["items"] = resolve(node.get("items", {"type": "string"}))

        return {k: v for k, v in out.items() if k in _ALLOWED_KEYS or k == "properties"}

    root = resolve(schema)
    root.pop("nullable", None)
    return root


# --------------------------------------------------------------------------- #
# Providers
# --------------------------------------------------------------------------- #


def _loads(text: str) -> dict[str, Any]:
    """Parse JSON that may come back wrapped in a markdown fence."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        text = text.rsplit("```", 1)[0]
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMError(f"Model returned non-JSON: {text[:300]!r}") from exc


class GeminiLLM:
    def __init__(self, api_key: str, model: str = "gemini-2.5-flash", timeout: float = 90.0):
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    async def complete_json(
        self,
        *,
        system: str,
        prompt: str,
        schema: dict[str, Any],
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
                "responseSchema": to_gemini_schema(schema),
                "maxOutputTokens": 4096,
            },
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

        try:
            text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Gemini returned no text: {resp.text[:500]}") from exc
        return _loads(text)


class OpenRouterLLM:
    """OpenAI-compatible chat completions with JSON mode."""

    def __init__(self, api_key: str, model: str = "google/gemini-2.5-flash", timeout: float = 90.0):
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    async def complete_json(
        self,
        *,
        system: str,
        prompt: str,
        schema: dict[str, Any],
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "HTTP-Referer": "https://localhost",
            "X-Title": "catalog-copilot",
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await post_with_retry(
                client, OPENROUTER_URL, json=payload, headers=headers
            )

        if resp.status_code >= 400:
            raise LLMError(f"OpenRouter {resp.status_code}: {resp.text[:500]}")

        try:
            text = resp.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"OpenRouter returned no text: {resp.text[:500]}") from exc
        return _loads(text)


class MockLLM:
    """Deterministic stand-in. Last response repeats once the queue is drained."""

    def __init__(self, responses: list[Any]):
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def complete_json(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        item = self._responses.pop(0) if len(self._responses) > 1 else self._responses[0]
        return item if isinstance(item, dict) else json.loads(item)


def get_llm(settings: Settings) -> JsonLLM:
    if settings.offline:
        raise LLMError("Offline mode is on: use the heuristic extractor instead.")
    if not settings.api_key:
        raise LLMError(
            "No API key found. Put GEMINI_API_KEY=... in .env, or run with --offline."
        )
    if settings.provider == "openrouter":
        return OpenRouterLLM(settings.api_key, settings.llm_model)
    return GeminiLLM(settings.api_key, settings.llm_model)
