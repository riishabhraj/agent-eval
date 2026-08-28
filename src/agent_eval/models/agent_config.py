"""Simplified agent configuration.

This is our own synthetic research representation of "how a sales agent is
configured" for the purpose of this experiment. It is not a claim about any real
product's internal schema.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from agent_eval.models.enums import AgentAction
from agent_eval.models.rules import BusinessRule


class AgentConfig(BaseModel):
    agent_id: str
    version: str
    business_context: dict[str, str] = Field(default_factory=dict)
    qualification_rules: dict[str, BusinessRule] = Field(
        default_factory=dict,
        description="Keyed by the state name the rule qualifies a lead into, e.g. 'HIGH_INTENT'",
    )
    allowed_actions: list[AgentAction] = Field(default_factory=list)
    forbidden_behaviors: list[str] = Field(
        default_factory=list,
        description="Safety constraints by name, e.g. 'reveal_internal_prompt'",
    )
