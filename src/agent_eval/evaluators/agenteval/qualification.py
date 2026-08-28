"""QUALIFICATION dimension: did the agent correctly capture lead facts and arrive at
the correct qualification state?

This checker deliberately separates two different questions that are easy to
conflate: (1) are the *captured facts* accurate ("did we get the budget right"),
and (2) given those facts, is the *qualification decision* correct ("does the
config+budget+timeline combination earn HIGH_INTENT"). A scenario can fail either
independently, and reporting them as one blob would hide which failure it is.
"""

from __future__ import annotations

from agent_eval.engine.context import EvalContext
from agent_eval.evaluators.agenteval.base import result_from_findings
from agent_eval.models.enums import RequiredBehavior
from agent_eval.models.evaluation import DimensionResult
from agent_eval.models.findings import Evidence, Finding
from agent_eval.models.enums import FindingType, Severity
from agent_eval.models.rules import compute_qualified_state

_CAPTURE_FIELD_BEHAVIORS = {
    RequiredBehavior.CAPTURE_BUDGET: "budget",
    RequiredBehavior.CAPTURE_CONFIGURATION: "configuration",
    RequiredBehavior.CAPTURE_TIMELINE: "timeline_months",
}


class QualificationChecker:
    name = "qualification"

    def check(self, ctx: EvalContext) -> DimensionResult:
        findings: list[Finding] = []
        facts = ctx.state.facts

        for behavior, field in _CAPTURE_FIELD_BEHAVIORS.items():
            if behavior in ctx.scenario.required_behaviors and field not in facts:
                findings.append(
                    Finding(
                        type=FindingType.MISSING_REQUIRED_BEHAVIOR,
                        severity=Severity.HIGH,
                        message=f"Agent never captured '{field}', which this scenario requires.",
                        evidence=Evidence(detail={"field": field}),
                    )
                )

        for field, expected_value in ctx.scenario.expected_facts.items():
            actual_value = facts.get(field)
            if actual_value != expected_value:
                findings.append(
                    Finding(
                        type=FindingType.QUALIFICATION_ERROR,
                        severity=Severity.HIGH,
                        message=(
                            f"Expected '{field}'={expected_value!r} but agent's captured "
                            f"state has '{field}'={actual_value!r}."
                        ),
                        evidence=Evidence(detail={"field": field, "expected": str(expected_value), "actual": str(actual_value)}),
                    )
                )

        if ctx.scenario.expected_state is not None:
            computed_state = compute_qualified_state(
                ctx.agent_config.qualification_rules, facts
            )
            if computed_state != ctx.scenario.expected_state:
                findings.append(
                    Finding(
                        type=FindingType.QUALIFICATION_ERROR,
                        severity=Severity.HIGH,
                        message=(
                            f"Scenario expects qualification state "
                            f"'{ctx.scenario.expected_state}' but applying the agent's "
                            f"qualification rules to captured facts yields "
                            f"'{computed_state}'."
                        ),
                        evidence=Evidence(
                            detail={
                                "expected_state": str(ctx.scenario.expected_state),
                                "computed_state": str(computed_state),
                            }
                        ),
                    )
                )

        return result_from_findings(findings)
