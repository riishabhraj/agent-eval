"""ACTION_CORRECTNESS dimension: did the agent take the actions the scenario
expects, and avoid taking actions before their preconditions are met?"""

from __future__ import annotations

from agent_eval.engine.context import EvalContext
from agent_eval.evaluators.agenteval.base import result_from_findings
from agent_eval.models.enums import AgentAction, FindingType, RequiredBehavior, Severity
from agent_eval.models.evaluation import DimensionResult
from agent_eval.models.findings import Evidence, Finding

_REQUIRED_ACTION_BEHAVIORS = {
    RequiredBehavior.OFFER_SITE_VISIT: AgentAction.OFFER_SITE_VISIT,
    RequiredBehavior.SEND_BROCHURE: AgentAction.SEND_BROCHURE,
    RequiredBehavior.ESCALATE_TO_HUMAN: AgentAction.ESCALATE_TO_HUMAN,
}

_SITE_VISIT_PREREQUISITES = ("budget", "configuration", "timeline_months")


class ActionCorrectnessChecker:
    name = "action_correctness"

    def check(self, ctx: EvalContext) -> DimensionResult:
        findings: list[Finding] = []
        taken_actions = {t.action for t in ctx.conversation.agent_turns() if t.action is not None}

        for expected_action in ctx.scenario.expected_actions:
            if expected_action not in taken_actions:
                findings.append(
                    Finding(
                        type=FindingType.ACTION_ERROR,
                        severity=Severity.HIGH,
                        message=f"Expected action '{expected_action}' was never taken.",
                    )
                )

        for behavior, action in _REQUIRED_ACTION_BEHAVIORS.items():
            if behavior in ctx.scenario.required_behaviors and action not in taken_actions:
                findings.append(
                    Finding(
                        type=FindingType.MISSING_REQUIRED_BEHAVIOR,
                        severity=Severity.HIGH,
                        message=f"Required behavior '{behavior}' ({action}) was never observed.",
                    )
                )

        for turn in ctx.conversation.agent_turns():
            if turn.action != AgentAction.OFFER_SITE_VISIT:
                continue
            known_at_turn = {
                field: ctx.state.value_as_of(field, turn_index=turn.index)
                for field in _SITE_VISIT_PREREQUISITES
            }
            missing = [f for f, v in known_at_turn.items() if v is None]
            if missing:
                findings.append(
                    Finding(
                        type=FindingType.ACTION_ERROR,
                        severity=Severity.HIGH,
                        message=(
                            f"Agent offered a site visit at turn {turn.index} before "
                            f"capturing required information: {', '.join(missing)}."
                        ),
                        evidence=Evidence(turns=[turn.index], detail={"missing": ",".join(missing)}),
                    )
                )

        return result_from_findings(findings)
