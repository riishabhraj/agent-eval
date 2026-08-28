"""Conversation state reconstruction from a transcript.

Why this is a distinct step from extraction: extraction turns *one turn's text*
into a partial fact dict. State reconstruction folds those partial dicts over the
whole conversation to answer "what does the agent's model of the world look like
at turn N", and records *when* each field last changed — which is exactly the
information the state-consistency checker needs to detect stale values (the agent
using an old budget after the user updated it).

Algorithm: single left-to-right pass over turns, O(turns) with O(1) work per turn
(the fixed slot set is small), so overall O(turns * fields) — trivial at
conversation length. On each user turn, run the extractor; for every field it
returns, if the value differs from the current known value, record an update event
(field, old, new, turn_index) and advance the "current" value. Agent turns are not
folded into state (the user is the source of truth for facts about themselves) but
are scanned separately by checkers that need to compare what the agent *said*
against the state as of that point in the conversation.

Limitation: this only detects staleness the extractor can see. If the agent just
silently drops a field instead of restating a wrong value, that is invisible to
state reconstruction and shows up instead as a MISSING_REQUIRED_BEHAVIOR finding
from a different checker — the two failure classes are deliberately not merged.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from agent_eval.engine.extraction import FactExtractor
from agent_eval.models.conversation import Conversation
from agent_eval.models.enums import Speaker


class FieldUpdate(BaseModel):
    field: str
    old_value: Any | None
    new_value: Any
    turn_index: int


class StateSnapshot(BaseModel):
    """The reconstructed state as of a given point, plus the full update history."""

    facts: dict[str, Any] = Field(default_factory=dict)
    last_updated_turn: dict[str, int] = Field(default_factory=dict)
    updates: list[FieldUpdate] = Field(default_factory=list)

    def value_as_of(self, field: str, turn_index: int) -> Any | None:
        """The value of `field` as known at `turn_index` (i.e. from updates strictly
        before this turn). Used to check whether an agent turn is using stale state."""
        value: Any | None = None
        for update in self.updates:
            if update.turn_index >= turn_index:
                break
            if update.field == field:
                value = update.new_value
        return value


class StateReconstructor:
    def __init__(self, extractor: FactExtractor | None = None) -> None:
        self._extractor = extractor or FactExtractor()

    def reconstruct(self, conversation: Conversation) -> StateSnapshot:
        snapshot = StateSnapshot()
        for turn in conversation.turns:
            if turn.speaker != Speaker.USER:
                continue
            extracted = self._extractor.extract_turn(turn.text)
            for field, new_value in extracted.items():
                old_value = snapshot.facts.get(field)
                if old_value != new_value:
                    snapshot.updates.append(
                        FieldUpdate(
                            field=field,
                            old_value=old_value,
                            new_value=new_value,
                            turn_index=turn.index,
                        )
                    )
                snapshot.facts[field] = new_value
                snapshot.last_updated_turn[field] = turn.index
        return snapshot
