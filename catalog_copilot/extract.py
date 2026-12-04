"""Raw listing -> validated Product.

The interesting part is not the prompt, it is the repair loop: a model that
returns one bad enum value must not take the ingest down. `extract_with_repair`
sends the validation error back and asks again, which fixes the large majority
of real failures.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from pydantic import ValidationError

from .llm import JsonLLM, LLMError
from .schemas import Category, ExtractedProduct, Product, RawListing

SYSTEM = (
    "You normalise messy product listings into a catalog record. "
    "Return only JSON matching the schema. Never invent specifications that are "
    "not in the text. "
    "`summary` is one or two sentences (40-400 characters) describing what the "
    "product is and who it is for. "
    "`features` lists every concrete capability or spec stated in the text as a "
    "short phrase, for example \"30-hour battery\" or \"3-minute quick charge\". "
    "`attributes` holds explicitly stated values as short key/value strings, for "
    "example \"weight\": \"250 g\", \"color\": \"Midnight Black\"; if the text "
    "states a spec (weight, finish, battery, memory, storage, dimensions), it "
    "belongs here. "
    "`audience` names the people the text says the product is for; `use_cases` "
    "names the activities it mentions or directly implies. "
    "`id` is a lowercase slug of the model name."
)


class ExtractionError(RuntimeError):
    """The listing could not be turned into a valid Product."""


def build_prompt(listing: RawListing, schema: dict[str, Any] | None = None) -> str:
    schema = schema or ExtractedProduct.model_json_schema()
    return (
        f"SOURCE ID: {listing.source_id}\n"
        f"LISTING:\n{listing.raw_text}\n\n"
        f"JSON SCHEMA:\n{json.dumps(schema, indent=2)}"
    )


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    return slug[:80] or "item"


async def _once(listing: RawListing, llm: JsonLLM, prompt: str) -> Product:
    data = await llm.complete_json(
        system=SYSTEM,
        prompt=prompt,
        schema=ExtractedProduct.model_json_schema(),
    )
    # These two are ours, not the model's: a model that returns an empty
    # `image_paths` list would otherwise pass validation and silently drop the
    # image. `setdefault` is not enough -- it only fills a *missing* key.
    data["source_id"] = listing.source_id
    data["image_paths"] = listing.image_paths
    data.setdefault("id", slugify(f"{data.get('brand', '')} {data.get('name', '')}"))
    extracted = ExtractedProduct.model_validate(data)
    payload = extracted.model_dump(exclude={"attributes"})
    payload["attributes"] = {pair.name: pair.value for pair in extracted.attributes}
    return Product.model_validate(payload)


async def extract_with_repair(
    listing: RawListing, llm: JsonLLM, attempts: int = 2
) -> Product:
    """Try, then feed the validation error back to the model once (or more)."""
    prompt = build_prompt(listing)
    last_error: Exception | None = None

    for _ in range(attempts):
        try:
            return await _once(listing, llm, prompt)
        except (ValidationError, LLMError) as exc:
            last_error = exc
            prompt = (
                build_prompt(listing)
                + "\n\nYour previous answer failed validation with:\n"
                + f"{exc}\nReturn corrected JSON only."
            )

    raise ExtractionError(f"{listing.source_id}: {last_error}") from last_error


async def extract_many(
    listings: list[RawListing], llm: JsonLLM, concurrency: int = 4
) -> tuple[list[Product], list[tuple[str, str]]]:
    """Extract concurrently; return successes and (source_id, error) pairs."""
    gate = asyncio.Semaphore(concurrency)

    async def run(listing: RawListing):
        async with gate:
            return await extract_with_repair(listing, llm)

    results = await asyncio.gather(*(run(x) for x in listings), return_exceptions=True)

    products: list[Product] = []
    failures: list[tuple[str, str]] = []
    for listing, result in zip(listings, results):
        if isinstance(result, BaseException):
            failures.append((listing.source_id, str(result)))
        else:
            products.append(result)
    return products, failures


# --------------------------------------------------------------------------- #
# Offline path
# --------------------------------------------------------------------------- #

# Deliberately dumb: this exists so tests and the demo run without an API key.
# It is a stub, not the product. Do not "improve" it -- real extraction is the
# LLM path above.

_CATEGORY_KEYWORDS: dict[Category, tuple[str, ...]] = {
    Category.headphones: ("headphone", "over-ear", "anc", "earbud"),
    Category.laptop: ("laptop", "macbook", "notebook", "ultrabook"),
    Category.camera: ("camera", "mirrorless", "dslr", "lens"),
    Category.coffee_maker: ("espresso", "grinder", "coffee", "brew"),
    Category.running_shoes: ("running shoe", "trainer", "sneaker", "shoe"),
    Category.backpack: ("backpack", "daypack", "rucksack", "bag"),
    Category.monitor: ("monitor", "display", "screen"),
    Category.keyboard: ("keyboard", "mechanical", "keycap"),
    Category.smartwatch: ("smartwatch", "watch"),
    Category.speaker: ("speaker", "soundbar", "audio"),
}

_BRANDS = (
    "Peak Design", "Fujifilm", "Keychron", "Breville", "OpenRouter", "Garmin",
    "Osprey", "Sonos", "Canon", "Hoka", "Nike", "Sony", "Bose", "Apple",
    "Dell", "Fellow", "LG",
)

_COLORS = {
    "midnight black": "Midnight Black",
    "carbon black": "Carbon Black",
    "matte black": "Matte Black",
    "white smoke": "White Smoke",
    "stainless steel": "Stainless Steel",
    "charcoal": "Charcoal",
    "silver": "Silver",
    "black": "Black",
    "white": "White",
    "grey": "Grey",
    "gray": "Grey",
    "blue": "Blue",
    "red": "Red",
    "green": "Green",
}

_PRICE_RE = re.compile(r"\$\s*([\d,]+(?:\.\d{1,2})?)|([\d,]+(?:\.\d{1,2})?)\s*(?:USD|dollars)", re.I)
_WEIGHT_RE = re.compile(r"([\d.]+)\s*(kg|g)\b", re.I)
_AUDIENCE_RE = re.compile(
    r"\b(?:best for|ideal for|great for|aimed at|suits|for)\s+([^.;]{3,80})", re.I
)


def _pick_category(text: str) -> Category:
    lowered = text.lower()
    best: tuple[int, int, Category] | None = None  # (-hits, first_pos, category)
    for category, words in _CATEGORY_KEYWORDS.items():
        hits = 0
        first = len(lowered)
        for word in words:
            pos = lowered.find(word)
            if pos >= 0:
                hits += 1
                first = min(first, pos)
        if hits and (best is None or (-hits, first) < (best[0], best[1])):
            best = (-hits, first, category)
    if best is None:
        raise ExtractionError("could not infer a category from the listing")
    return best[2]


def _name_from(text: str) -> str:
    """First clause, cut at a comma when the comma is not inside parentheses."""
    clause = re.split(r"\s+[-\u2014]\s+|\.\s+", text, maxsplit=1)[0].strip(" .")
    if "," in clause:
        head = clause.split(",", 1)[0].strip()
        if len(head) >= 12 and head.count("(") == head.count(")"):
            clause = head
    clause = re.sub(r"\s+", " ", clause).strip(" .")
    if len(clause) > 60:
        clause = clause[:60].rsplit(" ", 1)[0]
    return clause


def heuristic_extract(listing: RawListing) -> Product:
    """Regex-based fallback used by `--offline` and the test suite."""
    text = listing.raw_text.strip()
    lowered = text.lower()

    price_match = _PRICE_RE.search(text)
    if not price_match:
        raise ExtractionError(f"{listing.source_id}: no price found")
    price = float((price_match.group(1) or price_match.group(2)).replace(",", ""))

    brand = next((b for b in _BRANDS if b.lower() in lowered), None)
    if brand is None:
        # The stub has no brand dictionary for a 103-item catalogue, and a
        # hard-coded list would rot. A supplier listing starts with the brand,
        # so take the first capitalised token of the name.
        head = _name_from(text).split()
        if not head or not head[0][:1].isupper():
            raise ExtractionError(f"{listing.source_id}: no brand found")
        brand = head[0]

    name = _name_from(text)

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    summary = " ".join(sentences[:2])[:400]
    if len(summary) < 40:
        summary = f"{summary} {text}"[:400]

    attributes: dict[str, str] = {}
    color = next((label for token, label in _COLORS.items() if token in lowered), None)
    if color:
        attributes["color"] = color
    weight = _WEIGHT_RE.search(text)
    if weight:
        attributes["weight"] = f"{weight.group(1)} {weight.group(2)}"

    audience = [m.group(1).strip() for m in _AUDIENCE_RE.finditer(text)][:3]
    features = [s.rstrip(".") for s in sentences[1:5] if len(s) <= 120]

    return Product(
        id=slugify(name),
        source_id=listing.source_id,
        name=name,
        brand=brand,
        category=_pick_category(text),
        price_usd=price,
        summary=summary,
        features=features,
        attributes=attributes,
        audience=audience,
        image_paths=listing.image_paths,
    )
