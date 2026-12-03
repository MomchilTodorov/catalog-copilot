"""Derive the labelled query set from the catalogue's traits.

Hand-labelling 100+ documents is slow and drifts: the label and the corpus
disagree the moment someone edits a listing. Here each query is a *filter* over
the reference catalogue, so the gold answer is computed from the same data the
retriever sees. A filter cannot disagree with itself.

Two honest caveats, written down rather than hidden:

- `expected` is capped at five ids so Recall@5 can reach 1.0. For broad filters
  that means the gold set is a subset, not "all relevant documents".
- The original twenty queries are kept verbatim in `seed_queries.json`. They
  labelled the first sixteen products by hand, so they stay comparable across
  releases.

    python scripts/expand_queries.py
    python scripts/expand_queries.py --check   # print gold answers
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

REFERENCE = ROOT / "data/reference/products.json"
SEED = ROOT / "data/eval/seed_queries.json"
OUT = ROOT / "data/eval/queries.json"
MAX_EXPECTED = 5

# Each spec: text, optional category/categories, exact attrs, numeric bounds,
# explicit extra ids for the hand-labelled seed products, and a cap.
SPECS: list[dict] = [
    # --- headphones -------------------------------------------------------- #
    dict(q="over-ear headphones that mute an open-plan office", category="headphones",
         attrs={"anc": "strong", "form": "over-ear"}, extra=["src-001", "src-002"]),
    dict(q="light wireless headphones I can wear all day", category="headphones",
         attrs={"anc": "light"}, extra=[]),
    dict(q="wired headphones for listening at home", category="headphones",
         attrs={"wireless": "no"}),
    dict(q="earbuds for running that stay in my ears", category="headphones",
         attrs={"form": "in-ear"}),
    dict(q="cheap headphones for a student", category="headphones", max_price=80),

    # --- laptops ----------------------------------------------------------- #
    dict(q="a laptop I can carry all day without noticing it", category="laptop",
         attrs_max={"weight_kg": 1.3}, extra=["src-003"]),
    dict(q="32 GB of memory for running containers locally", category="laptop",
         attrs={"ram_gb": "32"}, extra=["src-004"]),
    dict(q="a big 17-inch desktop replacement for gaming", category="laptop",
         attrs_min={"screen_in": 16}),
    dict(q="a cheap laptop for a student under 700", category="laptop", max_price=700),

    # --- cameras ----------------------------------------------------------- #
    dict(q="a camera with in-body stabilisation for handheld video", category="camera",
         attrs={"ibis": "yes"}, extra=["src-005"]),
    dict(q="full-frame camera that works in low light", category="camera",
         attrs={"sensor": "full-frame"}, extra=["src-006"]),
    dict(q="40 megapixel camera for street photography", category="camera",
         attrs={"megapixels": "40"}, extra=["src-005"]),
    dict(q="first camera for a beginner on a budget", category="camera", max_price=800),

    # --- coffee ------------------------------------------------------------ #
    dict(q="espresso machine that grinds the beans itself", category="coffee_maker",
         attrs={"kind": "espresso", "grinder": "built-in"}, extra=["src-007"]),
    dict(q="pour-over setup for one cup", category="coffee_maker",
         attrs={"kind": "pour_over"}),
    dict(q="drip coffee maker for an office kitchen", category="coffee_maker",
         attrs={"kind": "drip"}),

    # --- running shoes ----------------------------------------------------- #
    dict(q="maximum cushioning for long road runs", category="running_shoes",
         attrs={"cushion": "max", "terrain": "road"}, extra=["src-009"]),
    dict(q="trail shoes with grip for technical descents", category="running_shoes",
         attrs={"terrain": "trail"}),
    dict(q="stability shoes for overpronation", category="running_shoes",
         attrs={"support": "stability"}),
    dict(q="fast shoes for tempo and race day", category="running_shoes",
         attrs={"cushion": "firm", "terrain": "road"}),

    # --- backpacks --------------------------------------------------------- #
    dict(q="backpack that swallows a 16-inch laptop on the commute", category="backpack",
         attrs={"laptop_in": "16"}, extra=["src-011"]),
    dict(q="carry-on pack for a two-week trip", category="backpack",
         attrs={"style": "travel", "capacity_l": "40"}),
    dict(q="waterproof backpack for cycling in the rain", category="backpack",
         attrs={"waterproof": "yes"}),

    # --- monitors ---------------------------------------------------------- #
    dict(q="27-inch 5K display for photo editing", category="monitor",
         attrs={"resolution": "5k"}),
    dict(q="4K monitor that charges my laptop over USB-C", category="monitor",
         attrs={"resolution": "4k", "usbc": "yes"}),
    dict(q="high refresh rate monitor for gaming", category="monitor",
         attrs_min={"refresh_hz": 144}),

    # --- keyboards --------------------------------------------------------- #
    dict(q="compact mechanical keyboard I can take travelling", category="keyboard",
         attrs={"wireless": "yes"}, extra=["src-014"]),
    dict(q="hot-swappable keyboard for trying new switches", category="keyboard",
         attrs={"hotswap": "yes"}),
    dict(q="full-size wireless keyboard for spreadsheets", category="keyboard",
         attrs={"layout": "full"}),

    # --- wearables --------------------------------------------------------- #
    dict(q="watch with multi-day battery for ultramarathons", category="smartwatch",
         attrs_min={"battery_days": 20}),
    dict(q="triathlon watch with GPS", category="smartwatch",
         attrs={"sport": "triathlon"}),
    dict(q="smartwatch for notifications from an iPhone", category="smartwatch",
         attrs={"sport": "general", "display": "amoled"}),

    # --- speakers ---------------------------------------------------------- #
    dict(q="speaker for multi-room music at home", category="speaker",
         attrs={"multiroom": "yes"}, extra=["src-016"]),
    dict(q="portable speaker for the beach with long battery", category="speaker",
         attrs={"kind": "portable"}, attrs_min={"battery_h": 20}),
    dict(q="small speaker for a bedroom under 100", category="speaker", max_price=100),

    # --- cross-category ---------------------------------------------------- #
    # Curated gold sets: a single filter cannot express "these three things
    # together", and inventing one would make the label arbitrary.
    dict(q="gear for a weekend photography trip",
         expect=["peak-design-everyday-backpack-20l", "fujifilm-x100vi"]),
    dict(q="set up a quiet desk for video calls",
         expect=["bose-quietcomfort-ultra-headphones", "dell-s2722qc"]),
    dict(q="train for and race a marathon",
         expect=["nike-vaporfly-3", "garmin-forerunner-265"]),
]


def _number(value: str) -> float:
    try:
        return float(str(value).replace(" ", ""))
    except ValueError:
        return float("-inf")


def matches(product: dict, spec: dict) -> bool:
    category = spec.get("category")
    if category and product["category"] != category:
        return False
    categories = spec.get("categories")
    if categories and product["category"] not in categories:
        return False

    attributes = product.get("attributes", {})
    for key, value in spec.get("attrs", {}).items():
        if attributes.get(key) != value:
            return False
    for key, value in spec.get("attrs_min", {}).items():
        if _number(attributes.get(key, "")) < value:
            return False
    for key, value in spec.get("attrs_max", {}).items():
        if _number(attributes.get(key, "")) > value:
            return False

    price = product["price_usd"]
    if "max_price" in spec and price > spec["max_price"]:
        return False
    if "min_price" in spec and price < spec["min_price"]:
        return False
    return True


def build(products: list[dict]) -> list[dict]:
    by_product_id = {p["id"]: p["source_id"] for p in products}
    queries: list[dict] = []
    for spec in SPECS:
        if "expect" in spec:
            expected = [by_product_id[i] for i in spec["expect"]]
            queries.append(
                {
                    "query": spec["q"],
                    "expected": expected,
                    "note": "curated gold set (cross-category intent)",
                }
            )
            continue

        expected = [p["source_id"] for p in products if matches(p, spec)]
        expected = sorted(expected)[: MAX_EXPECTED - len(spec.get("extra", []))]
        expected += [x for x in spec.get("extra", []) if x not in expected]
        if not expected:
            raise SystemExit(f"query has no gold answers: {spec['q']}")
        if len(expected) > MAX_EXPECTED:
            raise SystemExit(f"query has {len(expected)} answers, cap is {MAX_EXPECTED}: {spec['q']}")
        queries.append(
            {
                "query": spec["q"],
                "expected": expected,
                "note": "derived by filter from data/reference/products.json",
            }
        )
    return queries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="print the gold answers")
    args = parser.parse_args()

    products = json.loads(REFERENCE.read_text(encoding="utf-8"))
    by_id = {p["source_id"]: p for p in products}

    generated = build(products)
    seed = json.loads(SEED.read_text(encoding="utf-8"))
    for item in seed:
        item.setdefault("note", "hand-labelled against the original 16 products")

    queries = seed + generated
    ids = [q["query"] for q in queries]
    assert len(ids) == len(set(ids)), "duplicate query text"

    if args.check:
        for item in generated:
            names = ", ".join(by_id[s]["name"] for s in item["expected"])
            print(f"{item['query']}\n    -> {names}")
        return

    OUT.write_text(json.dumps(queries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(queries)} queries -> data/eval/queries.json")
    print(f"  {len(seed)} hand-labelled + {len(generated)} derived")
    sizes = sorted(len(q["expected"]) for q in queries)
    print(f"  gold set sizes: min={sizes[0]} median={sizes[len(sizes) // 2]} max={sizes[-1]}")


if __name__ == "__main__":
    main()
