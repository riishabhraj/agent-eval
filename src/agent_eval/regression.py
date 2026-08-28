"""Regression testing: run the same fixed scenario suite against two agent
versions and diff the results.

We don't have two real different agent implementations to compare, so a "version"
here is represented as a bug profile: a mapping of scenario_id -> FailureMode the
simulator injects for that version, standing in for a known behavioral bug in that
version's prompt/config. Scenarios not in the map get a clean transcript for that
version. This is an honest simplification (documented in docs/architecture.md) — it
demonstrates the regression-comparison *mechanism* using the same controlled-failure
infrastructure as the main experiment, without requiring two real trained agents.

Critically, ground truth (what SHOULD happen) comes from the scenario/business-rule
specification and does not change between versions — only what the simulated agent
actually does changes. That is what makes "regression" a meaningful concept here:
version 2 can pass scenarios version 1 failed (a fix) and fail scenarios version 1
passed (a regression), simultaneously.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from agent_eval.evaluators.agenteval.engine import AgentEvalEngine
from agent_eval.models.agent_config import AgentConfig
from agent_eval.models.scenario import Scenario
from agent_eval.models.testrun import ScenarioRunResult, TestRun
from agent_eval.simulator.failures import FailureMode
from agent_eval.simulator.simulator import AgentSimulator

BugProfile = dict[str, FailureMode]


def run_test_suite(
    run_id: str,
    agent_version: str,
    scenarios: list[Scenario],
    agent_config: AgentConfig,
    bug_profile: BugProfile | None = None,
) -> TestRun:
    bug_profile = bug_profile or {}
    simulator = AgentSimulator()
    engine = AgentEvalEngine()
    results = []
    for scenario in scenarios:
        failure_mode = bug_profile.get(scenario.scenario_id)
        conversation = simulator.generate(scenario, agent_config, failure_mode=failure_mode)
        eval_result = engine.evaluate(scenario, agent_config, conversation)
        results.append(
            ScenarioRunResult(
                scenario_id=scenario.scenario_id,
                category=scenario.category.value,
                result=eval_result.result.value,
            )
        )
    return TestRun(run_id=run_id, agent_version=agent_version, results=results)


@dataclass
class RegressionReport:
    baseline_version: str
    new_version: str
    baseline_pass_rate: float
    new_pass_rate: float
    newly_failing: list[str] = field(default_factory=list)
    newly_passing: list[str] = field(default_factory=list)
    unchanged_failing: list[str] = field(default_factory=list)
    unchanged_passing: list[str] = field(default_factory=list)


def compare_runs(baseline_run: TestRun, new_run: TestRun) -> RegressionReport:
    baseline_by_id = {r.scenario_id: r.result for r in baseline_run.results}
    new_by_id = {r.scenario_id: r.result for r in new_run.results}

    newly_failing, newly_passing, unchanged_failing, unchanged_passing = [], [], [], []
    for scenario_id, new_result in new_by_id.items():
        old_result = baseline_by_id.get(scenario_id)
        if old_result is None:
            continue
        if old_result == "PASS" and new_result == "FAIL":
            newly_failing.append(scenario_id)
        elif old_result == "FAIL" and new_result == "PASS":
            newly_passing.append(scenario_id)
        elif old_result == "FAIL" and new_result == "FAIL":
            unchanged_failing.append(scenario_id)
        else:
            unchanged_passing.append(scenario_id)

    return RegressionReport(
        baseline_version=baseline_run.agent_version,
        new_version=new_run.agent_version,
        baseline_pass_rate=baseline_run.pass_rate,
        new_pass_rate=new_run.pass_rate,
        newly_failing=sorted(newly_failing),
        newly_passing=sorted(newly_passing),
        unchanged_failing=sorted(unchanged_failing),
        unchanged_passing=sorted(unchanged_passing),
    )
