from __future__ import annotations

from agent_eval.models.testrun import TestRun
from agent_eval.regression import RegressionReport


def render_test_run(run: TestRun, agent_id: str = "demo-sales-agent") -> str:
    lines = [
        "AgentEval Report",
        "================",
        "",
        f"Agent: {agent_id}",
        f"Version: {run.agent_version}",
        f"Scenarios: {run.total}",
        f"Passed: {run.passed}",
        f"Failed: {run.failed}",
        f"Pass Rate: {run.pass_rate:.0%}",
    ]
    failing = [r for r in run.results if r.result == "FAIL"]
    if failing:
        lines += ["", "Failures", "--------"]
        for r in failing:
            lines += [f"[{r.category}] {r.scenario_id}", ""]
    return "\n".join(lines)


def render_regression_report(report: RegressionReport) -> str:
    lines = [
        "Regression Report",
        "==================",
        "",
        f"{report.baseline_version} -> {report.new_version}",
        f"Overall pass rate: {report.baseline_pass_rate:.0%} -> {report.new_pass_rate:.0%}",
        "",
        f"Newly failing (regressions): {len(report.newly_failing)}",
    ]
    for scenario_id in report.newly_failing:
        lines.append(f"  - {scenario_id}")
    lines += ["", f"Newly passing (fixed): {len(report.newly_passing)}"]
    for scenario_id in report.newly_passing:
        lines.append(f"  - {scenario_id}")
    lines += [
        "",
        f"Unchanged passing: {len(report.unchanged_passing)}",
        f"Unchanged failing: {len(report.unchanged_failing)}",
    ]
    return "\n".join(lines)
