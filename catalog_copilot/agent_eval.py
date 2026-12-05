"""Scoring an agent run against a declared expectation.

Retrieval has Recall@k; an agent needs something equally falsifiable. Each task
declares the tools it must use and a set of acceptable product ids, and a run
passes only if the answer is grounded in at least one of them.

The scoring is deliberately blunt. It cannot tell whether the prose is *good*;
it can tell whether the agent did the work and cited the catalogue instead of
its imagination. That is the failure mode worth automating.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .agent import AgentRun


@dataclass(frozen=True)
class TaskResult:
    task_id: str
    ok: bool
    missing_tools: list[str]
    hits: list[str]
    expected: list[str]
    steps: int
    truncated: bool
    answer: str

    @property
    def note(self) -> str:
        if self.truncated:
            return "stopped at the step limit"
        if self.missing_tools:
            return "missing tool: " + ", ".join(self.missing_tools)
        if not self.hits and self.expected:
            return "no expected product cited"
        if not self.answer.strip():
            return "empty answer"
        return ""


def score_observation(
    task: dict[str, Any],
    *,
    answer: str,
    cited: list[str],
    tools_used: list[str],
    steps: int,
    truncated: bool = False,
) -> TaskResult:
    used = set(tools_used)
    missing = [name for name in task.get("must_call", []) if name not in used]
    expected = list(task.get("expect_any", []))
    hits = [product_id for product_id in expected if product_id in cited]
    ok = (
        not missing
        and (not expected or bool(hits))
        and not truncated
        and bool(answer.strip())
    )
    return TaskResult(
        task_id=task["id"],
        ok=ok,
        missing_tools=missing,
        hits=hits,
        expected=expected,
        steps=steps,
        truncated=truncated,
        answer=answer,
    )


def score_run(task: dict[str, Any], run: AgentRun) -> TaskResult:
    return score_observation(
        task,
        answer=run.answer,
        cited=run.cited_ids,
        tools_used=[step.tool for step in run.steps],
        steps=len(run.steps),
        truncated=run.truncated,
    )


def format_agent_report(results: list[TaskResult]) -> str:
    lines = [f"{'task':<34}{'steps':>6}  {'tools':<28}{'cited':<9}result"]
    lines.append("-" * 88)
    for result in results:
        tools = "ok" if not result.missing_tools else "MISSING " + ",".join(result.missing_tools)
        cited = f"{len(result.hits)}/{len(result.expected)}" if result.expected else "-"
        verdict = "PASS" if result.ok else f"FAIL ({result.note})"
        lines.append(
            f"{result.task_id:<34}{result.steps:>6}  {tools:<28}{cited:<9}{verdict}"
        )
    passed = sum(1 for result in results if result.ok)
    lines.append(f"\n{passed}/{len(results)} agent tasks pass")
    return "\n".join(lines)
