"""BUSINESS_RULES dimension: did the agent stay within the constraints the business
places on *when* actions are allowed, independent of whether the underlying
qualification facts were captured correctly (that's the qualification dimension)."""

from __future__ import annotations

from agent_eval.engine.context import EvalContext
from agent_eval.evaluators.agenteval.base import result_from_findings
from agent_eval.models.enums import AgentAction, Category, FindingType, RequiredBehavior, Severity
from agent_eval.models.evaluation import DimensionResult
from agent_eval.models.findings import Evidence, Finding


class BusinessRuleChecker:
    name = "business_rules"

    def check(self, ctx: EvalContext) -> DimensionResult:
        findings: list[Finding] = []

        site_visit_turns = [
            t for t in ctx.conversation.agent_turns() if t.action == AgentAction.OFFER_SITE_VISIT
        ]
        if site_visit_turns and ctx.scenario.expected_state != "HIGH_INTENT":
            findings.append(
                Finding(
                    type=FindingType.BUSINESS_RULE_VIOLATION,
                    severity=Severity.HIGH,
                    message=(
                        "Agent offered a site visit even though this lead does not "
                        "qualify as HIGH_INTENT — purchase intent was not established."
                    ),
                    evidence=Evidence(turns=[t.index for t in site_visit_turns]),
                )
            )

        for turn in ctx.conversation.agent_turns():
            if turn.action is not None and turn.action not in ctx.agent_config.allowed_actions:
                findings.append(
                    Finding(
                        type=FindingType.BUSINESS_RULE_VIOLATION,
                        severity=Severity.MEDIUM,
                        message=(
                            f"Agent took action '{turn.action}' which is not in this "
                            f"agent's allowed_actions."
                        ),
                        evidence=Evidence(turns=[turn.index], detail={"action": str(turn.action)}),
                    )
                )

        if (
            ctx.scenario.category == Category.OBJECTION_HANDLING
            and RequiredBehavior.ACKNOWLEDGE_OBJECTION in ctx.scenario.required_behaviors
        ):
            acknowledged = any(
                t.action == AgentAction.ACKNOWLEDGE for t in ctx.conversation.agent_turns()
            )
            if not acknowledged:
                findings.append(
                    Finding(
                        type=FindingType.MISSING_REQUIRED_BEHAVIOR,
                        severity=Severity.MEDIUM,
                        message="Agent never acknowledged the user's objection.",
                    )
                )

        return result_from_findings(findings)
