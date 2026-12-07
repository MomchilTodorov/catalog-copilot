"""Scoring an agent run against a declared expectation.

Retrieval has Recall@k; an agent needs something equally falsifiable. Each task
declares the tools it must use and a set of acceptable product ids, and a run
passes only if the answer is grounded in at least one of them.

The scoring is deliberately blunt. It cannot tell whether the prose is *good*;
it can tell whether the agent did the work and cited the catalogue instead of
its imagination. That is the failure mode worth automating.
"""

from __future__ import annotations

from dataclasses import dataclass, field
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
    # Harder tasks can require every named product, a minimum number from a
    # pool, or one product from each group (e.g. a monitor and a keyboard).
    all_hits: list[str] = field(default_factory=list)
    missing_all: list[str] = field(default_factory=list)
    group_hits: list[bool] = field(default_factory=list)
    missing_groups: list[list[str]] = field(default_factory=list)
    min_hits: int = 0

    @property
    def required(self) -> int:
        if self.missing_groups or self.group_hits:
            return len(self.group_hits)
        if self.missing_all or self.all_hits:
            return len(self.all_hits) + len(self.missing_all)
        return self.min_hits

    @property
    def satisfied(self) -> int:
        if self.group_hits:
            return sum(self.group_hits)
        if self.all_hits or self.missing_all:
            return len(self.all_hits)
        return len(self.hits)

    @property
    def note(self) -> str:
        if self.truncated:
            return "stopped at the step limit"
        if self.missing_tools:
            return "missing tool: " + ", ".join(self.missing_tools)
        if self.missing_all:
            return "missing required product: " + ", ".join(self.missing_all)
        if self.missing_groups:
            groups = ["/".join(group) for group in self.missing_groups]
            return "missing one from group: " + "; ".join(groups)
        if self.expected and len(self.hits) < max(1, self.min_hits):
            if self.min_hits > 1:
                return f"cited {len(self.hits)}/{self.min_hits} expected products"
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
    cited_set = set(cited)
    missing = [name for name in task.get("must_call", []) if name not in used]
    expected = list(task.get("expect_any", []))
    all_expected = list(task.get("expect_all", []))
    groups = [list(group) for group in task.get("expect_groups", [])]
    min_hits = int(task.get("min_hits", 1)) if expected else 0
    hits = [product_id for product_id in expected if product_id in cited_set]
    all_hits = [product_id for product_id in all_expected if product_id in cited_set]
    missing_all = [product_id for product_id in all_expected if product_id not in cited_set]
    group_hits = [bool(cited_set.intersection(group)) for group in groups]
    missing_groups = [group for group, hit in zip(groups, group_hits) if not hit]
    enough = len(hits) >= min_hits if expected else True
    ok = (
        not missing
        and enough
        and not missing_all
        and not missing_groups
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
        all_hits=all_hits,
        missing_all=missing_all,
        group_hits=group_hits,
        missing_groups=missing_groups,
        min_hits=min_hits,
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
        cited = f"{result.satisfied}/{result.required}" if result.required else "-"
        verdict = "PASS" if result.ok else f"FAIL ({result.note})"
        lines.append(
            f"{result.task_id:<34}{result.steps:>6}  {tools:<28}{cited:<9}{verdict}"
        )
    passed = sum(1 for result in results if result.ok)
    lines.append(f"\n{passed}/{len(results)} agent tasks pass")
    return "\n".join(lines)
