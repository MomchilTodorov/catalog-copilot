"""A blind human-evaluation sheet for the three agent engines.

The automated score can say a run cited the catalogue and stayed grounded. It
cannot say whether the answer is useful. This module turns the saved runs into
a blinded rating sheet: each task's three answers are relabelled A/B/C, the
engine key is kept separately, and a person rates relevance, grounding and
helpfulness without knowing which system wrote what.

    python scripts/human_eval.py sheet
    # fill ratings in data/processed/human_eval_sheet.csv
    python scripts/human_eval.py score

The script is deliberately small. The hard part is the protocol, not the code:
one rater who did not write the prompts, all answers for a task on one screen,
and no engine labels until the sheet is scored.
"""

from __future__ import annotations

import csv
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

DIMENSIONS = ("relevance", "grounding", "helpfulness")
LABELS = ("A", "B", "C")


def build_sheet(
    tasks: list[dict[str, Any]],
    answers: dict[str, dict[str, str]],
    *,
    seed: int = 7,
) -> tuple[list[dict[str, str]], dict[str, str]]:
    """Return blinded rows and the task+label -> engine key.

    Engines missing an answer are skipped, so the sheet also works when only two
    systems ran a task.
    """
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []
    key: dict[str, str] = {}

    for task in tasks:
        by_engine = {
            engine: text
            for engine, text in answers.get(task["id"], {}).items()
            if text and text.strip()
        }
        if not by_engine:
            continue
        engines = sorted(by_engine)
        rng.shuffle(engines)
        for label, engine in zip(LABELS, engines):
            rows.append(
                {
                    "task_id": task["id"],
                    "question": task["question"],
                    "label": label,
                    "answer": by_engine[engine],
                    **{dimension: "" for dimension in DIMENSIONS},
                    "notes": "",
                }
            )
            key[f"{task['id']}:{label}"] = engine
    return rows, key


def read_ratings(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_sheet(path: Path, rows: Iterable[dict[str, str]]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)


def _rating(row: dict[str, str], dimension: str) -> float | None:
    value = (row.get(dimension) or "").strip()
    if not value:
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if 1 <= number <= 5 else None


def summarize(
    rows: list[dict[str, str]], key: dict[str, str]
) -> dict[str, dict[str, Any]]:
    """Mean rating per engine and dimension, plus task wins by mean score."""
    scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    per_task: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    rated: dict[str, int] = defaultdict(int)

    for row in rows:
        engine = key.get(f"{row['task_id']}:{row['label']}")
        if not engine:
            continue
        values = [value for dim in DIMENSIONS if (value := _rating(row, dim)) is not None]
        for dimension in DIMENSIONS:
            value = _rating(row, dimension)
            if value is not None:
                scores[engine][dimension].append(value)
        if values:
            per_task[row["task_id"]][engine].append(statistics.mean(values))
            rated[engine] += 1

    summary: dict[str, dict[str, Any]] = {}
    for engine, dimensions in scores.items():
        summary[engine] = {
            dimension: round(statistics.mean(values), 2) if values else None
            for dimension, values in dimensions.items()
        }
        summary[engine]["rated"] = rated[engine]
        summary[engine]["overall"] = (
            round(
                statistics.mean(
                    value for values in dimensions.values() for value in values
                ),
                2,
            )
            if any(dimensions.values())
            else None
        )

    wins: dict[str, int] = defaultdict(int)
    for task_id, engines in per_task.items():
        best = max(statistics.mean(values) for values in engines.values())
        for engine, values in engines.items():
            if abs(statistics.mean(values) - best) < 1e-9:
                wins[engine] += 1
    for engine in summary:
        summary[engine]["wins"] = wins.get(engine, 0)
    return summary
