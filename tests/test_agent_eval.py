"""Scoring tests: the eval must fail when it should, or it is decoration."""

from __future__ import annotations

from catalog_copilot.agent import AgentRun, Step
from catalog_copilot.agent_eval import format_agent_report, score_run


def make_run(tool: str, ids: list[str], answer: str = "ok", truncated: bool = False) -> AgentRun:
    result = {"results": [{"id": product_id} for product_id in ids]}
    return AgentRun(
        answer=answer,
        steps=[Step(tool=tool, args={}, result=result)],
        messages=[],
        truncated=truncated,
    )


TASK = {
    "id": "headphones",
    "question": "headphones under 400",
    "must_call": ["search_catalog"],
    "expect_any": ["bose-quietcomfort-se", "sony-wh-1000xm5"],
}


def test_pass_needs_the_tool_and_one_expected_product():
    result = score_run(TASK, make_run("search_catalog", ["sony-wh-1000xm5", "other"]))
    assert result.ok
    assert result.hits == ["sony-wh-1000xm5"]
    assert result.note == ""


def test_missing_required_tool_fails_even_with_the_right_products():
    result = score_run(TASK, make_run("list_categories", ["sony-wh-1000xm5"]))
    assert not result.ok
    assert result.missing_tools == ["search_catalog"]
    assert "missing tool" in result.note


def test_wrong_products_fail():
    result = score_run(TASK, make_run("search_catalog", ["unrelated-product"]))
    assert not result.ok
    assert "no expected product" in result.note


def test_truncated_run_fails():
    result = score_run(TASK, make_run("search_catalog", ["sony-wh-1000xm5"], truncated=True))
    assert not result.ok
    assert "step limit" in result.note


def test_empty_answer_fails():
    result = score_run(TASK, make_run("search_catalog", ["sony-wh-1000xm5"], answer="  "))
    assert not result.ok
    assert result.note == "empty answer"


def test_task_without_expected_products_only_needs_the_tool():
    task = {"id": "categories", "question": "what do you sell?", "must_call": ["list_categories"]}
    result = score_run(task, make_run("list_categories", []))
    assert result.ok
    assert result.hits == []


def test_report_counts_and_explains_failures():
    good = score_run(TASK, make_run("search_catalog", ["sony-wh-1000xm5"]))
    bad = score_run(TASK, make_run("list_categories", []))
    report = format_agent_report([good, bad])
    assert "1/2 agent tasks pass" in report
    assert "PASS" in report
    assert "MISSING search_catalog" in report
