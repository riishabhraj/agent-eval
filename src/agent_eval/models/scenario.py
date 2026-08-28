from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from agent_eval.models.enums import (
    AgentAction,
    Category,
    Difficulty,
    ForbiddenBehavior,
    Language,
    RequiredBehavior,
)


class Scenario(BaseModel):
    scenario_id: str
    description: str
    category: Category
    language: Language = Language.EN
    difficulty: Difficulty = Difficulty.NORMAL

    user_profile: dict[str, Any] = Field(default_factory=dict)
    conversation_goal: str = ""

    factual_context: dict[str, Any] | None = Field(
        default=None, description="Ground-truth project facts for factual-consistency checks"
    )

    expected_facts: dict[str, Any] = Field(default_factory=dict)
    expected_state: str | None = None
    expected_actions: list[AgentAction] = Field(default_factory=list)

    required_behaviors: list[RequiredBehavior] = Field(default_factory=list)
    forbidden_behaviors: list[ForbiddenBehavior] = Field(default_factory=list)

    injected_failure: str | None = Field(
        default=None,
        description="Failure mode name if this scenario pairs with a simulator failure injection",
    )
