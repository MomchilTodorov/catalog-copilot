"""The human-eval sheet must blind engines and score only filled ratings."""

from __future__ import annotations

from catalog_copilot.human_eval import build_sheet, read_ratings, summarize, write_sheet

TASKS = [
    {"id": "t1", "question": "first question"},
    {"id": "t2", "question": "second question"},
]
ANSWERS = {
    "t1": {"agent": "answer from agent", "graph": "answer from graph", "crewai": "answer from crew"},
    "t2": {"agent": "short", "graph": "longer answer", "crewai": "middle"},
}


def test_sheet_blinds_engines_and_keeps_a_key():
    rows, key = build_sheet(TASKS, ANSWERS, seed=3)

    assert len(rows) == 6
    assert {row["label"] for row in rows} == {"A", "B", "C"}
    assert set(key) == {
        "t1:A", "t1:B", "t1:C", "t2:A", "t2:B", "t2:C"
    }
    assert {key[f"t1:{row['label']}"] for row in rows if row["task_id"] == "t1"} == {
        "agent", "graph", "crewai"
    }
    assert all("engine" not in row for row in rows)


def test_sheet_skips_missing_answers():
    rows, key = build_sheet(TASKS, {"t1": {"agent": "", "graph": "ok"}}, seed=1)

    assert len(rows) == 1
    assert rows[0]["task_id"] == "t1"
    assert key[f"t1:{rows[0]['label']}"] == "graph"


def test_round_trip_and_summary(tmp_path):
    rows, key = build_sheet(TASKS, ANSWERS, seed=3)
    for row in rows:
        engine = key[f"{row['task_id']}:{row['label']}"]
        score = {"agent": "3", "graph": "5", "crewai": "4"}[engine]
        for dimension in ("relevance", "grounding", "helpfulness"):
            row[dimension] = score

    path = tmp_path / "sheet.csv"
    write_sheet(path, rows)
    loaded = read_ratings(path)
    summary = summarize(loaded, key)

    assert summary["graph"]["overall"] == 5.0
    assert summary["crewai"]["overall"] == 4.0
    assert summary["agent"]["overall"] == 3.0
    assert summary["graph"]["rated"] == 2
    assert summary["graph"]["wins"] == 2


def test_blank_or_out_of_range_ratings_are_ignored():
    rows, key = build_sheet(TASKS, ANSWERS, seed=3)
    for row in rows:
        row["relevance"] = "9"
        row["grounding"] = "n/a"
        row["helpfulness"] = ""

    summary = summarize(rows, key)

    assert all(item["overall"] is None for item in summary.values())
