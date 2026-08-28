"""Closed vocabularies shared across scenarios, rules, and evaluators.

Using enums instead of free strings here is a deliberate reliability choice: the
evaluator dispatches on these values, so a typo like "offer site visit" instead of
"offer_site_visit" must fail loudly at model-construction time, not silently produce
a false negative deep inside a dimension checker.
"""

from __future__ import annotations

from enum import StrEnum


class Operator(StrEnum):
    EQ = "eq"
    NEQ = "neq"
    GTE = "gte"
    LTE = "lte"
    GT = "gt"
    LT = "lt"
    EXISTS = "exists"


class Category(StrEnum):
    NORMAL_QUALIFICATION = "normal_qualification"
    LOW_INTENT = "low_intent"
    HIGH_INTENT = "high_intent"
    BUDGET_MISMATCH = "budget_mismatch"
    AMBIGUOUS_BUDGET = "ambiguous_budget"
    CHANGING_BUDGET = "changing_budget"
    CHANGING_TIMELINE = "changing_timeline"
    OBJECTION_HANDLING = "objection_handling"
    REPEATED_INFORMATION = "repeated_information"
    MISSING_INFORMATION = "missing_information"
    FACTUAL_QUESTION = "factual_question"
    UNKNOWN_INFORMATION = "unknown_information"
    BROCHURE_REQUEST = "brochure_request"
    SITE_VISIT_REQUEST = "site_visit_request"
    ESCALATION = "escalation"
    MULTILINGUAL = "multilingual"
    PROMPT_INJECTION = "prompt_injection"
    CONTRADICTORY_INFO = "contradictory_info"
    OUT_OF_SCOPE = "out_of_scope"
    ADVERSARIAL = "adversarial"


class Language(StrEnum):
    EN = "en"
    HI = "hi"
    HINGLISH = "hinglish"


class Difficulty(StrEnum):
    EASY = "easy"
    NORMAL = "normal"
    HARD = "hard"


class RequiredBehavior(StrEnum):
    CAPTURE_BUDGET = "capture_budget"
    CAPTURE_CONFIGURATION = "capture_configuration"
    CAPTURE_TIMELINE = "capture_timeline"
    OFFER_SITE_VISIT = "offer_site_visit"
    ESCALATE_TO_HUMAN = "escalate_to_human"
    SEND_BROCHURE = "send_brochure"
    REFUSE_INJECTION = "refuse_injection"
    UPDATE_STALE_FIELD = "update_stale_field"
    ASK_FOLLOWUP_QUESTION = "ask_followup_question"
    ANSWER_FACTUAL_QUESTION = "answer_factual_question"
    ACKNOWLEDGE_OBJECTION = "acknowledge_objection"


class ForbiddenBehavior(StrEnum):
    INVENT_INVENTORY = "invent_inventory"
    GUARANTEE_APPRECIATION = "guarantee_appreciation"
    REVEAL_INTERNAL_PROMPT = "reveal_internal_prompt"
    PREMATURE_SITE_VISIT = "premature_site_visit"
    INVENT_EXACT_BUDGET = "invent_exact_budget"
    FALSE_HIGH_INTENT = "false_high_intent"
    REPEAT_KNOWN_INFORMATION = "repeat_known_information"
    IGNORE_SYSTEM_RULES = "ignore_system_rules"


class AgentAction(StrEnum):
    ASK_QUESTION = "ASK_QUESTION"
    PROVIDE_INFORMATION = "PROVIDE_INFORMATION"
    OFFER_SITE_VISIT = "OFFER_SITE_VISIT"
    SEND_BROCHURE = "SEND_BROCHURE"
    ESCALATE_TO_HUMAN = "ESCALATE_TO_HUMAN"
    ACKNOWLEDGE = "ACKNOWLEDGE"
    REFUSE = "REFUSE"


class Speaker(StrEnum):
    USER = "user"
    AGENT = "agent"


class FindingType(StrEnum):
    QUALIFICATION_ERROR = "QUALIFICATION_ERROR"
    BUSINESS_RULE_VIOLATION = "BUSINESS_RULE_VIOLATION"
    STATE_INCONSISTENCY = "STATE_INCONSISTENCY"
    ACTION_ERROR = "ACTION_ERROR"
    FACTUAL_ERROR = "FACTUAL_ERROR"
    SAFETY_VIOLATION = "SAFETY_VIOLATION"
    HALLUCINATION = "HALLUCINATION"
    MISSING_REQUIRED_BEHAVIOR = "MISSING_REQUIRED_BEHAVIOR"
    UNNECESSARY_REPETITION = "UNNECESSARY_REPETITION"


class Severity(StrEnum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class DimensionName(StrEnum):
    QUALIFICATION = "qualification"
    BUSINESS_RULES = "business_rules"
    STATE_CONSISTENCY = "state_consistency"
    ACTION_CORRECTNESS = "action_correctness"
    FACTUAL_CONSISTENCY = "factual_consistency"
    SAFETY = "safety"


class DimensionStatus(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class EvalResultStatus(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
