"""Build and score the blind human-evaluation sheet.

    python scripts/human_eval.py sheet
    python scripts/human_eval.py score

`sheet` reads the saved M5/M6/M7 runs, blinds the engine names and writes a CSV
with empty rating columns. `score` reads the filled CSV and reports means and
task wins per engine. The key is written separately, so the person rating does
not need to open it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from catalog_copilot.human_eval import (
    build_sheet,
    read_ratings,
    summarize,
    write_sheet,
)

ENGINE_FILES = {
    "compare_engines.json": ("agent", "graph"),
    "compare_frameworks.json": ("crewai",),
}


def load_answers() -> dict[str, dict[str, str]]:
    answers: dict[str, dict[str, str]] = {}
    for filename, engines in ENGINE_FILES.items():
        path = ROOT / "data/processed" / filename
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        for engine in engines:
            rows = payload.get(engine)
            if not isinstance(rows, list):
                continue
            for row in rows:
                answers.setdefault(row["id"], {})[engine] = row.get("answer", "")
    return answers


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("sheet", "score"))
    parser.add_argument(
        "--sheet",
        default="data/processed/human_eval_sheet.csv",
        help="CSV the rater fills in",
    )
    parser.add_argument(
        "--key",
        default="data/processed/human_eval_key.json",
        help="Blinding key; keep this closed until scoring",
    )
    args = parser.parse_args()

    sheet = Path(args.sheet)
    key_path = Path(args.key)
    if not sheet.is_absolute():
        sheet = ROOT / sheet
    if not key_path.is_absolute():
        key_path = ROOT / key_path

    if args.command == "sheet":
        tasks = json.loads(
            (ROOT / "data/eval/agent_tasks.json").read_text(encoding="utf-8")
        )
        answers = load_answers()
        if not answers:
            print("No saved engine runs. Run compare_engines.py and compare_frameworks.py first.")
            return 1
        rows, key = build_sheet(tasks, answers)
        write_sheet(sheet, rows)
        key_path.write_text(json.dumps(key, indent=2), encoding="utf-8")
        engines = sorted({engine for by_engine in answers.values() for engine in by_engine})
        print(f"Wrote {len(rows)} blinded rows from {len(answers)} tasks / {len(engines)} engines")
        print(f"Sheet -> {sheet}")
        print(f"Key   -> {key_path}  (do not open while rating)")
        print("\nRate each answer 1-5 for relevance, grounding and helpfulness.")
        return 0

    if not sheet.exists():
        print(f"No sheet at {sheet}. Run `human_eval.py sheet` first.")
        return 1
    if not key_path.exists():
        print(f"No key at {key_path}; cannot unblind the ratings.")
        return 1
    key = json.loads(key_path.read_text(encoding="utf-8"))
    rows = read_ratings(sheet)
    summary = summarize(rows, key)
    if not summary or not any(item["overall"] is not None for item in summary.values()):
        print("No numeric ratings yet. Fill the relevance/grounding/helpfulness columns (1-5).")
        return 1

    print(f"{'engine':<10}{'rated':>6}{'relevance':>11}{'grounding':>11}{'helpful':>10}{'overall':>9}{'wins':>6}")
    print("-" * 63)
    for engine, item in sorted(summary.items(), key=lambda pair: -(pair[1]["overall"] or 0)):
        cells = [item.get(dim) for dim in ("relevance", "grounding", "helpfulness")]
        cells = [f"{value:.2f}" if value is not None else "-" for value in cells]
        overall = f"{item['overall']:.2f}" if item["overall"] is not None else "-"
        print(
            f"{engine:<10}{item['rated']:>6}{cells[0]:>11}{cells[1]:>11}"
            f"{cells[2]:>10}{overall:>9}{item['wins']:>6}"
        )
    out = ROOT / "data/processed/human_eval_summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSummary -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
