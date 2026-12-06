"""The integration check must stay green without a key, a network or a model.

This is the test that would have caught a stage that only works in isolation:
the reference data, the offline extractor, the index, retrieval, the tool
surface, the agent loop, the MCP subprocess and the Gradio app all have to line
up. It is deliberately one test because the interesting failure is exactly the
seam between two stages.
"""

from __future__ import annotations

from catalog_copilot.verify import Check, format_report, run_checks


async def test_offline_end_to_end_checks_pass():
    checks = await run_checks()

    failed = [f"{check.name}: {check.detail}" for check in checks if not check.ok]
    assert not failed, "\n".join(failed)
    assert len(checks) == 10
    assert {check.name for check in checks} == {
        "data.products",
        "data.queries",
        "data.tasks",
        "extract.offline",
        "index.offline",
        "retrieval.dense",
        "tools.surface",
        "agent.scripted",
        "mcp.stdio",
        "app.build",
    }


def test_report_counts_failures():
    report = format_report(
        [
            Check("first", True, "fine", 0.01),
            Check("second", False, "broken", 0.02),
        ]
    )

    assert "PASS  first" in report
    assert "FAIL  second" in report
    assert "1/2 checks passed" in report
