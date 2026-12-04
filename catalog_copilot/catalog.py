"""Reading the processed catalogue from disk.

The CLI and the app must load products the same way; one function, one answer.
"""

from __future__ import annotations

import json
from pathlib import Path

from .schemas import Product


def load_products(path: Path) -> list[Product]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [Product.model_validate(item) for item in payload]
