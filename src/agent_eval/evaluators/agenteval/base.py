from __future__ import annotations

from typing import Protocol

from agent_eval.engine.context import EvalContext
from agent_eval.models.enums import DimensionStatus
from agent_eval.models.evaluation import DimensionResult
from agent_eval.models.findings import Finding


class DimensionChecker(Protocol):
    """One dimension checker = one independently testable unit of evaluation logic.
    Each checker only reads EvalContext; it never mutates shared state, so checkers
    can run in any order (the engine currently runs them sequentially for simplicity)."""

    name: str

    def check(self, ctx: EvalContext) -> DimensionResult: ...


def result_from_findings(findings: list[Finding]) -> DimensionResult:
    status = DimensionStatus.FAIL if findings else DimensionStatus.PASS
    return DimensionResult(status=status, findings=findings)
