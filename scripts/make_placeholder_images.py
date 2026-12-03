"""Generate flat placeholder images for each listing.

The multimodal stage needs *some* image per product. Rather than shipping stock
photos with unclear licensing, we draw deterministic PNG cards: category colour,
product label, and the source id. PNG rather than SVG because vision models do
not read SVG.

Replace this folder with real photos later and nothing else in the pipeline
changes.
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw/products.json"
OUT = ROOT / "data/raw/images"

W, H = 800, 600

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


def rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def guess_category(text: str) -> str:
    lowered = text.lower()
    for category, words in KEYWORDS.items():
        if any(word in lowered for word in words):
            return category
    return "backpack"


def wrap(text: str, width: int) -> str:
    words, lines, current = text.split(), [], ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) <= width:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return "\n".join(lines[:3])


def card(source_id: str, label: str, category: str) -> Image.Image:
    start, end = (rgb(c) for c in PALETTE[category])
    image = Image.new("RGB", (W, H))
    draw = ImageDraw.Draw(image)

    for y in range(H):
        t = y / (H - 1)
        draw.line(
            [(0, y), (W, y)],
            fill=tuple(int(start[i] + (end[i] - start[i]) * t) for i in range(3)),
        )

    draw.ellipse((520, 60, 700, 240), fill=None, outline=(255, 255, 255), width=2)
    draw.ellipse((20, 380, 280, 640), fill=None, outline=(255, 255, 255), width=2)

    title_font = ImageFont.load_default(size=40)
    meta_font = ImageFont.load_default(size=22)
    mono_font = ImageFont.load_default(size=16)

    draw.text((60, 250), wrap(label, 26), font=title_font, fill=(248, 250, 252))
    draw.text((60, 420), category.replace("_", " "), font=meta_font, fill=(203, 213, 225))
    draw.text((60, 548), source_id, font=mono_font, fill=(226, 232, 240))

    return image


def main() -> None:
    listings = json.loads(RAW.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    for item in listings:
        text = item["raw_text"]
        category = guess_category(text)
        label = text.split(".")[0].split(" - ")[0].strip()
        path = OUT / f"{item['source_id']}.png"
        card(item["source_id"], label, category).save(path, optimize=True)
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
