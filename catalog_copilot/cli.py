"""Command line entry point.

    python -m catalog_copilot extract --offline
    python -m catalog_copilot extract
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .config import ROOT, Settings
from .extract import ExtractionError, extract_many, heuristic_extract
from .llm import LLMError, get_llm
from .schemas import Product, RawListing


def _dedupe_ids(products: list[Product]) -> list[Product]:
    seen: dict[str, int] = {}
    for product in products:
        count = seen.get(product.id, 0) + 1
        seen[product.id] = count
        if count > 1:
            product.id = f"{product.id}-{count}"
    return products


def load_listings(path: Path) -> list[RawListing]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [RawListing.model_validate(item) for item in payload]


def cmd_extract(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    listings = load_listings(Path(args.input))
    if args.limit:
        listings = listings[: args.limit]

    if args.offline or settings.offline:
        print(f"Offline mode: heuristic extractor over {len(listings)} listings")
        products, failures = [], []
        for listing in listings:
            try:
                products.append(heuristic_extract(listing))
            except ExtractionError as exc:
                failures.append((listing.source_id, str(exc)))
    else:
        llm = get_llm(settings)
        print(f"{settings.provider}/{settings.llm_model}: {len(listings)} listings")
        products, failures = asyncio.run(extract_many(listings, llm))

    products = _dedupe_ids(products)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps([p.model_dump(mode="json") for p in products], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\nWrote {len(products)} products -> {out}")
    for product in products:
        print(f"  {product.id:<34} {product.category.value:<14} {product.price_usd:>9,.2f}")
    if failures:
        print(f"\n{len(failures)} failed:")
        for source_id, error in failures:
            print(f"  {source_id}: {error}")
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="catalog", description="Catalog Copilot")
    sub = parser.add_subparsers(dest="command", required=True)

    extract = sub.add_parser("extract", help="Turn raw listings into validated products")
    extract.add_argument("--input", default=str(ROOT / "data/raw/products.json"))
    extract.add_argument("--output", default=str(ROOT / "data/processed/products.json"))
    extract.add_argument("--offline", action="store_true", help="Skip the API, use the heuristic stub")
    extract.add_argument("--limit", type=int, default=None)
    extract.set_defaults(func=cmd_extract)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (LLMError, ExtractionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
