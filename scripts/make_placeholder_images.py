"""Generate flat placeholder images for each listing.

The multimodal stage needs *some* image per product. Rather than shipping stock
photos with unclear licensing, we draw deterministic SVG cards: category colour,
brand-ish label, and the source id. Replace this folder with real photos later
and nothing else in the pipeline changes.
"""

from __future__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw/products.json"
OUT = ROOT / "data/raw/images"

PALETTE = {
    "headphones": ("#1f2937", "#4b5563"),
    "laptop": ("#0f172a", "#334155"),
    "camera": ("#3f2d1f", "#7c5c3a"),
    "coffee_maker": ("#4a2c1a", "#8a5a34"),
    "running_shoes": ("#123c2e", "#2f7d5c"),
    "backpack": ("#2b2b2b", "#5a5a5a"),
    "monitor": ("#101827", "#2c3e57"),
    "keyboard": ("#22201d", "#514a40"),
    "smartwatch": ("#101010", "#3a3a3a"),
    "speaker": ("#1b1b2f", "#40406b"),
}

KEYWORDS = {
    "headphones": ("headphone", "over-ear", "anc"),
    "laptop": ("laptop", "macbook"),
    "camera": ("camera", "mirrorless"),
    "coffee_maker": ("espresso", "grinder", "coffee"),
    "running_shoes": ("running shoe", "trainer"),
    "backpack": ("backpack", "daypack"),
    "monitor": ("monitor",),
    "keyboard": ("keyboard",),
    "smartwatch": ("watch",),
    "speaker": ("speaker",),
}


def guess_category(text: str) -> str:
    lowered = text.lower()
    for category, words in KEYWORDS.items():
        if any(word in lowered for word in words):
            return category
    return "backpack"


def card(source_id: str, label: str, category: str) -> str:
    start, end = PALETTE[category]
    label = escape(label[:48])
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="800" height="600" viewBox="0 0 800 600">
  <defs>
    <linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="{start}"/>
      <stop offset="100%" stop-color="{end}"/>
    </linearGradient>
  </defs>
  <rect width="800" height="600" fill="url(#g)"/>
  <circle cx="640" cy="140" r="90" fill="#ffffff" opacity="0.06"/>
  <circle cx="120" cy="500" r="140" fill="#ffffff" opacity="0.04"/>
  <text x="60" y="300" font-family="Segoe UI, Helvetica, Arial, sans-serif"
        font-size="42" fill="#f8fafc" opacity="0.95">{label}</text>
  <text x="60" y="360" font-family="Segoe UI, Helvetica, Arial, sans-serif"
        font-size="20" fill="#cbd5e1" opacity="0.8">{category.replace('_', ' ')}</text>
  <text x="60" y="560" font-family="monospace" font-size="16"
        fill="#e2e8f0" opacity="0.55">{source_id}</text>
</svg>
"""


def main() -> None:
    listings = json.loads(RAW.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    for item in listings:
        text = item["raw_text"]
        category = guess_category(text)
        label = text.split(".")[0].split(" - ")[0].strip()
        path = OUT / f"{item['source_id']}.svg"
        path.write_text(card(item["source_id"], label, category), encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
