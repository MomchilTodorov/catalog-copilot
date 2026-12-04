"""Domain model for the catalog.

Everything downstream -- retrieval, agents, MCP tools -- speaks in these types.
If a record is not a valid `Product` it never reaches the index, which is the
whole point of the "structured generative AI" module: the LLM is allowed to
propose, pydantic decides.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class Category(str, Enum):
    headphones = "headphones"
    laptop = "laptop"
    camera = "camera"
    coffee_maker = "coffee_maker"
    running_shoes = "running_shoes"
    backpack = "backpack"
    monitor = "monitor"
    keyboard = "keyboard"
    smartwatch = "smartwatch"
    speaker = "speaker"


class RawListing(BaseModel):
    """Messy supplier input: prose, inconsistent units, no schema."""

    source_id: str = Field(min_length=3)
    raw_text: str = Field(min_length=10)
    image_paths: list[str] = Field(default_factory=list)


class Product(BaseModel):
    """Canonical catalog record.

    `extra="forbid"` matters: a model that invents a `discount` field fails
    validation instead of silently poisoning later stages.
    """

    model_config = {"extra": "forbid"}

    id: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$", max_length=80)
    source_id: str
    name: str = Field(min_length=2, max_length=120)
    brand: str = Field(min_length=1, max_length=60)
    category: Category
    price_usd: float = Field(gt=0, le=100_000)
    summary: str = Field(min_length=40, max_length=400)
    visual_description: str | None = Field(default=None, max_length=400)
    features: list[str] = Field(default_factory=list, max_length=8)
    attributes: dict[str, str] = Field(default_factory=dict)
    audience: list[str] = Field(default_factory=list)
    use_cases: list[str] = Field(default_factory=list)
    image_paths: list[str] = Field(default_factory=list)

    @field_validator("features", "audience", "use_cases")
    @classmethod
    def _clean_tags(cls, values: list[str]) -> list[str]:
        seen: set[str] = set()
        cleaned: list[str] = []
        for value in values:
            value = value.strip()
            if value and value.lower() not in seen:
                seen.add(value.lower())
                cleaned.append(value)
        return cleaned


class AttributePair(BaseModel):
    """One spec, as a pair.

    Gemini's structured-output schema subset has no `additionalProperties`, so a
    `dict[str, str]` compiles to an object with *no* properties and the model can
    never fill it. A list of pairs is the same information in a shape the API can
    actually express; `_once` folds it back into the dict the domain model wants.
    """

    name: str = Field(min_length=1, max_length=40)
    value: str = Field(min_length=1, max_length=80)


class ExtractedProduct(Product):
    """The extraction boundary: identical to `Product` except for attributes."""

    attributes: list[AttributePair] = Field(default_factory=list)

    @field_validator("attributes", mode="before")
    @classmethod
    def _accept_mapping(cls, value: Any) -> Any:
        # Models occasionally ignore the schema and return the old dict shape.
        # Accepting it here is cheaper than a repair round-trip.
        if isinstance(value, dict):
            return [{"name": key, "value": str(item)} for key, item in value.items()]
        return value
