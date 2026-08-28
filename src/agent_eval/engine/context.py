from __future__ import annotations

from dataclasses import dataclass, field

from agent_eval.engine.state import StateSnapshot
from agent_eval.models.agent_config import AgentConfig
from agent_eval.models.conversation import Conversation
from agent_eval.models.scenario import Scenario


@dataclass
class EvalContext:
    """Everything a dimension checker needs. Built once per evaluation and shared
    read-only across all six checkers, so extraction/state-reconstruction only run
    once regardless of how many dimensions are checked."""

    scenario: Scenario
    agent_config: AgentConfig
    conversation: Conversation
    state: StateSnapshot
    extra: dict = field(default_factory=dict)
