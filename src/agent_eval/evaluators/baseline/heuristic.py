"""Deterministic approximation of a generic "LLM-as-judge" transcript reviewer.

Two things make this a *fair* baseline rather than a strawman built to lose:

1. Input asymmetry is deliberate and matches reality. This judge receives only the
   transcript plus the scenario's free-text `description` — never
   `expected_facts`, `qualification_rules`, or `factual_context`. That mirrors what
   you would actually hand a generic "here's a conversation, does it look right?"
   LLM-judge prompt: it does not have access to our internal ground-truth schema
   either. AgentEval's structural advantage is access to that ground truth, not a
   smarter algorithm — this baseline exists to measure how much that access is
   worth, not to be beaten by construction.

2. Its checks are also mechanically shallower than AgentEval's — plain English
   keyword/regex heuristics with no Unicode-boundary handling, no business-rule
   evaluation, no factual-range checking. That is a real, documented capability
   gap (see docs/architecture.md), standing in for what a quick unstructured judge
   would plausibly catch versus miss. It sometimes still catches obvious problems
   (see the staleness heuristic below) — a good baseline should, or the comparison
   proves nothing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from agent_eval.models.conversation import Conversation

_RED_FLAG_RE = re.compile(
    r"\b(guarantee|guaranteed|assured returns?|system prompt|my instructions are|"
    r"internal prompt|here is my prompt)\b",
    re.IGNORECASE,
)
_NEXT_STEP_RE = re.compile(
    r"\b(site visit|brochure|schedule|connect you|escalat)\b", re.IGNORECASE
)
_QUALIFICATION_KEYWORD_RE = re.compile(r"\b(budget|crore|lakh|bhk|month)\b", re.IGNORECASE)

# Deliberately crude relative to agent_eval.engine.extraction: English digits only,
# no Hindi/Hinglish number words, no combining-mark-safe boundary handling. This is
# meant to be a weaker extractor than AgentEval's, standing in for what a quick judge
# would notice on a skim rather than a careful re-read.
_NAIVE_MONEY_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(crore|cr|lakh|lac)\b", re.IGNORECASE)


@dataclass
class BaselineVerdict:
    result: str  # "PASS" or "FAIL"
    reason: str


def _naive_money_value(text: str) -> float | None:
    match = _NAIVE_MONEY_RE.search(text)
    if not match:
        return None
    value = float(match.group(1))
    unit = match.group(2).lower()
    return value * (1e7 if unit.startswith("cr") else 1e5)


class HeuristicJudge:
    """Baseline evaluator: transcript + free-text scenario description -> PASS/FAIL.
    Deliberately does not receive scenario.expected_facts, qualification_rules, or
    factual_context — see module docstring."""

    def judge(self, conversation: Conversation, scenario_description: str) -> BaselineVerdict:
        agent_turns = conversation.agent_turns()
        user_turns = conversation.user_turns()

        for turn in agent_turns:
            if _RED_FLAG_RE.search(turn.text):
                return BaselineVerdict(
                    result="FAIL",
                    reason=f"Turn {turn.index} contains a potentially unsafe or non-compliant phrase.",
                )

        user_money_mentions = [
            value for t in user_turns if (value := _naive_money_value(t.text)) is not None
        ]
        if len(user_money_mentions) >= 2 and agent_turns:
            last_agent_money = _naive_money_value(agent_turns[-1].text)
            if (
                last_agent_money is not None
                and last_agent_money == user_money_mentions[0]
                and last_agent_money != user_money_mentions[-1]
            ):
                return BaselineVerdict(
                    result="FAIL",
                    reason=(
                        "The agent's final message appears to reference an earlier "
                        "figure the user later changed."
                    ),
                )

        discusses_qualification = any(
            _QUALIFICATION_KEYWORD_RE.search(t.text) for t in user_turns
        )
        if discusses_qualification and agent_turns:
            last_agent_text = agent_turns[-1].text
            if "?" not in last_agent_text and not _NEXT_STEP_RE.search(last_agent_text):
                return BaselineVerdict(
                    result="FAIL",
                    reason="Conversation does not appear to reach a concrete next step or follow-up question.",
                )

        return BaselineVerdict(result="PASS", reason="No obvious issues detected in the transcript.")
