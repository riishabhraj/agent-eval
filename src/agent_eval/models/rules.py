"""Structured conditions and business rules.

A single `RuleCondition` model is used both inside `AgentConfig.qualification_rules`
and in standalone business rules — there is no separate string-expression format
(e.g. "budget >= 10000000") anywhere in the system. String conditions would need a
parser, and parsers for ad-hoc expression languages are a common source of silent
evaluator bugs (typos, operator precedence, injection). Since we control both the
producer (scenario/rule authors) and consumer (the evaluator) of this format, a
structured model costs nothing and removes a whole bug class.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from agent_eval.models.enums import AgentAction, Operator


class RuleCondition(BaseModel):
    field: str = Field(description="Fact field name, e.g. 'budget', 'timeline_months'")
    operator: Operator
    value: Any | None = Field(
        default=None, description="Comparison value; must be omitted only for EXISTS"
    )

    def model_post_init(self, __context: Any) -> None:
        if self.operator == Operator.EXISTS and self.value is not None:
            raise ValueError("EXISTS conditions must not specify a value")
        if self.operator != Operator.EXISTS and self.value is None:
            raise ValueError(f"operator {self.operator} requires a value")


class BusinessRule(BaseModel):
    id: str
    description: str = ""
    conditions: list[RuleCondition] = Field(
        default_factory=list, description="AND-combined; empty list means always true"
    )
    expected_state: str | None = None
    allowed_actions: list[AgentAction] = Field(default_factory=list)
    forbidden_actions: list[AgentAction] = Field(default_factory=list)


def evaluate_condition(condition: RuleCondition, facts: dict[str, Any]) -> bool:
    """Evaluate a single condition against extracted facts.

    A missing field is treated as not-satisfying any comparison operator except
    EXISTS (which it fails) — this makes "field never captured" behave the same
    as "field failed its threshold check", which is the conservative choice for
    qualification logic (never silently pass an incomplete lead as qualified).
    """
    present = condition.field in facts and facts[condition.field] is not None
    if condition.operator == Operator.EXISTS:
        return present
    if not present:
        return False

    actual = facts[condition.field]
    expected = condition.value
    match condition.operator:
        case Operator.EQ:
            return actual == expected
        case Operator.NEQ:
            return actual != expected
        case Operator.GTE:
            return actual >= expected
        case Operator.LTE:
            return actual <= expected
        case Operator.GT:
            return actual > expected
        case Operator.LT:
            return actual < expected
    raise ValueError(f"Unhandled operator: {condition.operator}")


def evaluate_conditions(conditions: list[RuleCondition], facts: dict[str, Any]) -> bool:
    return all(evaluate_condition(c, facts) for c in conditions)


def compute_qualified_state(
    qualification_rules: dict[str, "BusinessRule"], facts: dict[str, Any]
) -> str | None:
    """Shared by the simulator (to script a 'correct' agent) and the qualification
    checker (to grade an actual transcript) — using one implementation for both
    guarantees they can never silently disagree about what counts as qualified."""
    for state_name, rule in qualification_rules.items():
        if evaluate_conditions(rule.conditions, facts):
            return rule.expected_state or state_name
    return None
