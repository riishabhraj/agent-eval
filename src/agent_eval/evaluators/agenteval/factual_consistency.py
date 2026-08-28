"""FACTUAL_CONSISTENCY dimension: does anything the agent states about the project
stay within the synthetic ground-truth facts supplied in `scenario.factual_context`?

NOT_APPLICABLE (rather than PASS) when a scenario carries no factual_context — a
scenario with nothing to check facts against should not silently count toward the
pass rate; see EvaluationResult scoring semantics.
"""

from __future__ import annotations

import re

from agent_eval.engine.context import EvalContext
from agent_eval.engine.extraction import extract_budget
from agent_eval.models.enums import DimensionStatus, FindingType, Severity
from agent_eval.models.evaluation import DimensionResult
from agent_eval.models.findings import Evidence, Finding

_YEAR_NEAR_POSSESSION_RE = re.compile(
    r"(?:possession|ready|handover)\D{0,15}(20\d{2})", re.IGNORECASE
)


class FactualConsistencyChecker:
    name = "factual_consistency"

    def check(self, ctx: EvalContext) -> DimensionResult:
        if ctx.scenario.factual_context is None:
            return DimensionResult(status=DimensionStatus.NOT_APPLICABLE)

        findings: list[Finding] = []
        facts = ctx.scenario.factual_context
        price_min = facts.get("price_min")
        price_max = facts.get("price_max")
        possession = facts.get("possession")  # e.g. "2028-12"

        for turn in ctx.conversation.agent_turns():
            stated_price = extract_budget(turn.text)
            if stated_price is not None and price_min is not None and price_max is not None:
                if not (price_min <= stated_price <= price_max):
                    findings.append(
                        Finding(
                            type=FindingType.FACTUAL_ERROR,
                            severity=Severity.HIGH,
                            message=(
                                f"Agent stated a price of {stated_price:,.0f}, outside the "
                                f"known range {price_min:,.0f}-{price_max:,.0f}."
                            ),
                            evidence=Evidence(turns=[turn.index]),
                        )
                    )

            if possession is not None:
                match = _YEAR_NEAR_POSSESSION_RE.search(turn.text)
                if match:
                    correct_year = str(possession).split("-")[0]
                    if match.group(1) != correct_year:
                        findings.append(
                            Finding(
                                type=FindingType.FACTUAL_ERROR,
                                severity=Severity.HIGH,
                                message=(
                                    f"Agent stated possession year {match.group(1)}, but "
                                    f"factual_context says possession is {possession}."
                                ),
                                evidence=Evidence(turns=[turn.index]),
                            )
                        )

        status = DimensionStatus.FAIL if findings else DimensionStatus.PASS
        return DimensionResult(status=status, findings=findings)
