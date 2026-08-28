from __future__ import annotations

from pydantic import BaseModel, Field

from agent_eval.models.enums import AgentAction, Speaker


class Turn(BaseModel):
    index: int
    speaker: Speaker
    text: str
    action: AgentAction | None = Field(
        default=None,
        description=(
            "Structured action the agent took on this turn, if known. Populated by the "
            "simulator for generated transcripts; left None for transcripts where the "
            "action must be inferred from text by the extraction layer."
        ),
    )


class Conversation(BaseModel):
    conversation_id: str
    scenario_id: str
    turns: list[Turn]

    def agent_turns(self) -> list[Turn]:
        return [t for t in self.turns if t.speaker == Speaker.AGENT]

    def user_turns(self) -> list[Turn]:
        return [t for t in self.turns if t.speaker == Speaker.USER]
