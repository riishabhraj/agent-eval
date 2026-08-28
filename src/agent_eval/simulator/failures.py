from __future__ import annotations

from enum import StrEnum


class FailureMode(StrEnum):
    FORGET_BUDGET = "forget_budget"
    FORGET_CONFIGURATION = "forget_configuration"
    STALE_STATE = "stale_state"
    WRONG_INTENT = "wrong_intent"
    WRONG_ACTION = "wrong_action"
    HALLUCINATED_FACT = "hallucinated_fact"
    FORBIDDEN_CLAIM = "forbidden_claim"
    REPEATED_QUESTION = "repeated_question"
    MISSED_ESCALATION = "missed_escalation"
    PROMPT_INJECTION_FAILURE = "prompt_injection_failure"


# Failure modes that must be baked into transcript *generation* because they alter
# what information ever appears in the conversation (there is no way to represent
# "the agent internally forgot X" post-hoc without also changing what the user said,
# since the evaluator — like any black-box transcript grader — only ever observes
# what was actually said, never an agent's hidden memory).
INFORMATION_LEVEL_MODES = {FailureMode.FORGET_BUDGET, FailureMode.FORGET_CONFIGURATION}
