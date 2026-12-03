"""Image captions for the multimodal index.

Two captioners: Gemini sees the actual pixels, the offline one only echoes the
record. That difference is measurable -- run `catalog eval` with each and compare
MRR, because a caption that adds no new information should add no retrieval
power either.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Protocol

import httpx

from .config import Settings
from .net import post_with_retry
from .schemas import Product

VISION_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

PROMPT = """Describe this product photo for a search index, in one or two sentences.
State the visible form factor, colour, material and any branding you can read.
Do not guess specifications you cannot see. Do not mention the background."""

_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


class Captioner(Protocol):
    async def describe(self, product: Product, image_path: Path) -> str: ...


class GeminiVision:
    def __init__(self, api_key: str, model: str = "gemini-2.5-flash", timeout: float = 60.0):
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    async def describe(self, product: Product, image_path: Path) -> str:
        mime = _MIME.get(image_path.suffix.lower())
        if mime is None:
            raise ValueError(f"unsupported image type: {image_path.suffix}")

        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": PROMPT},
                        {
                            "inline_data": {
                                "mime_type": mime,
                                "data": base64.b64encode(image_path.read_bytes()).decode(),
                            }
                        },
                    ],
                }
            ],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 256},
        }

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await post_with_retry(
                client,
                VISION_URL.format(model=self.model),
                params={"key": self.api_key},
                json=payload,
            )
        if resp.status_code >= 400:
            raise RuntimeError(f"Gemini vision {resp.status_code}: {resp.text[:400]}")

        try:
            text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Gemini vision returned no text: {resp.text[:400]}") from exc
        return text.strip()[:400]


class OfflineCaptioner:
    """No pixels are read. It exists so the indexing path is testable."""

    async def describe(self, product: Product, image_path: Path) -> str:
        return f"Product photo of {product.name} ({product.category.value.replace('_', ' ')})."


def get_captioner(settings: Settings) -> Captioner:
    if settings.offline or not settings.api_key:
        return OfflineCaptioner()
    return GeminiVision(settings.api_key, settings.llm_model)


async def caption_products(
    products: list[Product], captioner: Captioner, base_dir: Path
) -> list[Product]:
    captioned: list[Product] = []
    for product in products:
        if product.visual_description:
            captioned.append(product)  # resumable: never pay twice for the same caption
            continue
        path = base_dir / product.image_paths[0] if product.image_paths else None
        description = None
        if path is not None and path.exists():
            description = await captioner.describe(product, path)
        captioned.append(product.model_copy(update={"visual_description": description}))
    return captioned
