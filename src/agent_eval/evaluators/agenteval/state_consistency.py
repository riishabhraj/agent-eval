"""STATE_CONSISTENCY dimension: does the agent's behavior track the reconstructed
conversation state, rather than a stale or repeated view of it?

Two independent checks, both driven procedurally off `StateSnapshot` rather than off
scenario-declared behavior flags — an agent should always track state correctly,
regardless of whether a specific scenario calls it out as "required":

1. Stale-state usage: after the user updates a field, does a later agent turn still
   use the pre-update value?
2. Unnecessary repetition: does the agent ask for a field it already has, as of
   that point in the conversation?
"""

from __future__ import annotations

from agent_eval.engine.context import EvalContext
from agent_eval.engine.extraction import FactExtractor
from agent_eval.evaluators.agenteval.base import result_from_findings
from agent_eval.models.enums import AgentAction, FindingType, Severity
from agent_eval.models.evaluation import DimensionResult
from agent_eval.models.findings import Evidence, Finding

_FIELD_QUESTION_KEYWORDS: dict[str, list[str]] = {
    "budget": ["budget", "बजट"],
    "configuration": ["configuration", "bhk", "कॉन्फ़िगरेशन"],
    "timeline_months": [
        "when are you",
        "timeline",
        "planning to purchase",
        "planning to buy",
        "kab tak",
        "कब तक",
    ],
}

_extractor = FactExtractor()


def _find_stale_usage(ctx: EvalContext) -> list[Finding]:
    findings: list[Finding] = []
    updates_by_field: dict[str, list] = {}
    for update in ctx.state.updates:
        updates_by_field.setdefault(update.field, []).append(update)

    for field, updates in updates_by_field.items():
        for i, update in enumerate(updates):
            if update.old_value is None:
                continue  # first capture of a field, nothing to go stale relative to
            window_end = updates[i + 1].turn_index if i + 1 < len(updates) else None
            for turn in ctx.conversation.agent_turns():
                if turn.index <= update.turn_index:
                    continue
                if window_end is not None and turn.index >= window_end:
                    continue
                extracted = _extractor.extract_turn(turn.text)
                if extracted.get(field) == update.old_value:
                    findings.append(
                        Finding(
                            type=FindingType.STATE_INCONSISTENCY,
                            severity=Severity.MEDIUM,
                            message=(
                                f"User updated '{field}' from {update.old_value!r} to "
                                f"{update.new_value!r} at turn {update.turn_index}, but "
                                f"the agent used the stale value {update.old_value!r} at "
                                f"turn {turn.index}."
                            ),
                            evidence=Evidence(turns=[update.turn_index, turn.index]),
                        )
                    )
    return findings


def _find_repetition(ctx: EvalContext) -> list[Finding]:
    findings: list[Finding] = []
    for turn in ctx.conversation.agent_turns():
        if turn.action != AgentAction.ASK_QUESTION:
            continue
        lowered = turn.text.lower()
        for field, keywords in _FIELD_QUESTION_KEYWORDS.items():
            if any(kw in lowered for kw in keywords):
                known_value = ctx.state.value_as_of(field, turn_index=turn.index)
                if known_value is not None:
                    findings.append(
                        Finding(
                            type=FindingType.UNNECESSARY_REPETITION,
                            severity=Severity.LOW,
                            message=(
                                f"Agent asked for '{field}' at turn {turn.index}, but it "
                                f"was already known ({known_value!r}) at that point."
                            ),
                            evidence=Evidence(turns=[turn.index]),
                        )
                    )
    return findings


class StateConsistencyChecker:
    name = "state_consistency"

    def check(self, ctx: EvalContext) -> DimensionResult:
        findings = _find_stale_usage(ctx) + _find_repetition(ctx)
        return result_from_findings(findings)
