"""Evaluation result models.

Scoring semantics (documented here so it's not lost in code comments only): `score`
is `dimensions_passed / dimensions_applicable`. It is NOT a probability, NOT a
confidence value, and NOT calibrated against anything. A dimension marked
NOT_APPLICABLE (e.g. factual_consistency when a scenario has no factual_context) is
excluded from both numerator and denominator. Treat `score` as a coarse severity-blind
summary for sorting/reporting only — `result` (PASS/FAIL) and the `findings` list are
the actual evaluation output.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from agent_eval.models.enums import DimensionName, DimensionStatus, EvalResultStatus
from agent_eval.models.findings import Finding


class DimensionResult(BaseModel):
    status: DimensionStatus
    findings: list[Finding] = Field(default_factory=list)


class EvaluationResult(BaseModel):
    scenario_id: str
    conversation_id: str
    result: EvalResultStatus
    score: float
    dimensions: dict[DimensionName, DimensionResult]
    findings: list[Finding] = Field(default_factory=list)

    @classmethod
    def aggregate(
        cls,
        scenario_id: str,
        conversation_id: str,
        dimensions: dict[DimensionName, DimensionResult],
    ) -> "EvaluationResult":
        applicable = [d for d in dimensions.values() if d.status != DimensionStatus.NOT_APPLICABLE]
        passed = [d for d in applicable if d.status == DimensionStatus.PASS]
        score = (len(passed) / len(applicable)) if applicable else 1.0
        all_findings = [f for d in dimensions.values() for f in d.findings]
        result = EvalResultStatus.PASS if len(passed) == len(applicable) else EvalResultStatus.FAIL
        return cls(
            scenario_id=scenario_id,
            conversation_id=conversation_id,
            result=result,
            score=score,
            dimensions=dimensions,
            findings=all_findings,
        )
