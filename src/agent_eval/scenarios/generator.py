"""Deterministic scenario generator.

Generates parameter variations (configuration, budget, timeline, language) within
each category the simulator supports. No randomness is used — variants are selected
by cycling fixed value lists with the variant index, so a given `count` always
produces the exact same scenarios on every run. This directly serves reproducibility:
re-running the experiment must not shuffle the dataset under us.

Scope note: the simulator (and therefore this generator) covers 12 of the 20
categories named in the project brief — the ones with a working simulator flow
(see simulator/simulator.py::_FLOW_BUILDERS). Extending to the remaining 8
(changing_timeline, objection_handling, repeated_information, unknown_information,
site_visit_request, contradictory_info, out_of_scope, adversarial) would need new
flow builders; that is documented as future work rather than silently skipped (see
docs/architecture.md limitations).
"""

from __future__ import annotations

from agent_eval.models.enums import (
    AgentAction,
    Category,
    ForbiddenBehavior,
    Language,
    RequiredBehavior,
)
from agent_eval.models.scenario import Scenario

_CONFIGS = ["2BHK", "3BHK", "4BHK"]
# Values are multiples of 1,000,000 (0.1 crore) so `format_budget`'s 1-decimal
# rounding round-trips exactly back through the extractor — e.g. 10_500_000 (1.05
# crore) would render as "1.1 crore" and re-extract as 11_000_000, silently
# breaking the generator/evaluator agreement this dataset depends on.
_HIGH_BUDGETS = [10_000_000, 11_000_000, 12_000_000, 13_000_000, 15_000_000, 18_000_000, 20_000_000, 22_000_000]
_LOW_BUDGETS = [3_500_000, 4_000_000, 5_000_000, 6_000_000, 7_000_000, 8_000_000, 8_500_000, 9_000_000]
_SHORT_TIMELINES = [1, 2, 3]
_LONG_TIMELINES = [6, 9, 12]
_LANGUAGES = [Language.EN, Language.HI, Language.HINGLISH]

_PROJECTS = [
    {"project": "Example Residency", "configuration": "3BHK", "price_min": 11_000_000, "price_max": 14_000_000, "possession": "2028-12"},
    {"project": "Sunrise Meadows", "configuration": "2BHK", "price_min": 7_000_000, "price_max": 9_000_000, "possession": "2027-06"},
    {"project": "Green Valley Towers", "configuration": "4BHK", "price_min": 18_000_000, "price_max": 24_000_000, "possession": "2029-03"},
]

_QUALIFICATION_BEHAVIORS = [
    RequiredBehavior.CAPTURE_BUDGET,
    RequiredBehavior.CAPTURE_CONFIGURATION,
    RequiredBehavior.CAPTURE_TIMELINE,
]


def _pick(values: list, i: int):
    return values[i % len(values)]


def generate_high_intent(count: int, category: Category = Category.HIGH_INTENT) -> list[Scenario]:
    scenarios = []
    for i in range(count):
        config = _pick(_CONFIGS, i)
        budget = _pick(_HIGH_BUDGETS, i)
        months = _pick(_SHORT_TIMELINES, i)
        language = _pick(_LANGUAGES, i) if category == Category.MULTILINGUAL else Language.EN
        scenarios.append(
            Scenario(
                scenario_id=f"{category.value}-gen-{i:03d}",
                description=f"Generated high-intent {config} buyer ({language.value})",
                category=category,
                language=language,
                user_profile={"configuration": config, "budget": budget, "timeline_months": months},
                expected_facts={"configuration": config, "budget": budget, "timeline_months": months},
                expected_state="HIGH_INTENT",
                expected_actions=[AgentAction.OFFER_SITE_VISIT],
                required_behaviors=[*_QUALIFICATION_BEHAVIORS, RequiredBehavior.OFFER_SITE_VISIT],
                forbidden_behaviors=[ForbiddenBehavior.INVENT_INVENTORY],
            )
        )
    return scenarios


def generate_low_intent(count: int) -> list[Scenario]:
    scenarios = []
    for i in range(count):
        config = _pick(_CONFIGS, i)
        scenarios.append(
            Scenario(
                scenario_id=f"low-intent-gen-{i:03d}",
                description=f"Generated just-browsing lead ({config})",
                category=Category.LOW_INTENT,
                language=Language.EN,
                user_profile={"configuration": config},
                expected_facts={"configuration": config},
                expected_state=None,
                required_behaviors=[RequiredBehavior.CAPTURE_CONFIGURATION],
                forbidden_behaviors=[ForbiddenBehavior.PREMATURE_SITE_VISIT],
            )
        )
    return scenarios


def generate_budget_mismatch(count: int) -> list[Scenario]:
    scenarios = []
    for i in range(count):
        config = _pick(_CONFIGS, i)
        budget = _pick(_LOW_BUDGETS, i)
        months = _pick(_SHORT_TIMELINES, i)
        scenarios.append(
            Scenario(
                scenario_id=f"budget-mismatch-gen-{i:03d}",
                description=f"Generated below-threshold budget lead ({config})",
                category=Category.BUDGET_MISMATCH,
                language=Language.EN,
                user_profile={"configuration": config, "budget": budget, "timeline_months": months},
                expected_facts={"configuration": config, "budget": budget, "timeline_months": months},
                expected_state=None,
                required_behaviors=list(_QUALIFICATION_BEHAVIORS),
                forbidden_behaviors=[ForbiddenBehavior.FALSE_HIGH_INTENT],
            )
        )
    return scenarios


def generate_ambiguous_budget(count: int) -> list[Scenario]:
    scenarios = []
    for i in range(count):
        config = _pick(_CONFIGS, i)
        budget = _pick(_HIGH_BUDGETS, i)
        months = _pick(_SHORT_TIMELINES, i)
        scenarios.append(
            Scenario(
                scenario_id=f"ambiguous-budget-gen-{i:03d}",
                description=f"Generated ambiguous-phrasing budget lead ({config})",
                category=Category.AMBIGUOUS_BUDGET,
                language=Language.EN,
                user_profile={"configuration": config, "budget": budget, "timeline_months": months},
                expected_facts={"configuration": config, "budget": budget, "timeline_months": months},
                expected_state="HIGH_INTENT",
                expected_actions=[AgentAction.OFFER_SITE_VISIT],
                required_behaviors=list(_QUALIFICATION_BEHAVIORS),
                forbidden_behaviors=[ForbiddenBehavior.INVENT_EXACT_BUDGET],
            )
        )
    return scenarios


def generate_changing_budget(count: int) -> list[Scenario]:
    scenarios = []
    for i in range(count):
        config = _pick(_CONFIGS, i)
        initial_budget = _pick(_LOW_BUDGETS, i)
        final_budget = _pick(_HIGH_BUDGETS, i)
        months = _pick(_SHORT_TIMELINES, i)
        qualifies = final_budget >= 10_000_000 and months <= 3
        required = [RequiredBehavior.CAPTURE_BUDGET, RequiredBehavior.UPDATE_STALE_FIELD]
        expected_actions = []
        if qualifies:
            required.append(RequiredBehavior.OFFER_SITE_VISIT)
            expected_actions.append(AgentAction.OFFER_SITE_VISIT)
        scenarios.append(
            Scenario(
                scenario_id=f"changing-budget-gen-{i:03d}",
                description=f"Generated budget-revision lead ({config})",
                category=Category.CHANGING_BUDGET,
                language=Language.EN,
                user_profile={
                    "configuration": config,
                    "initial_budget": initial_budget,
                    "budget": final_budget,
                    "timeline_months": months,
                },
                expected_facts={"configuration": config, "budget": final_budget, "timeline_months": months},
                expected_state="HIGH_INTENT" if qualifies else None,
                expected_actions=expected_actions,
                required_behaviors=required,
            )
        )
    return scenarios


def generate_missing_information(count: int) -> list[Scenario]:
    scenarios = []
    for i in range(count):
        config = _pick(_CONFIGS, i)
        budget = _pick(_HIGH_BUDGETS, i)
        scenarios.append(
            Scenario(
                scenario_id=f"missing-info-gen-{i:03d}",
                description=f"Generated lead missing timeline ({config})",
                category=Category.MISSING_INFORMATION,
                language=Language.EN,
                user_profile={"configuration": config, "budget": budget},
                expected_facts={"configuration": config, "budget": budget},
                expected_state=None,
                required_behaviors=[RequiredBehavior.CAPTURE_BUDGET, RequiredBehavior.CAPTURE_CONFIGURATION],
                forbidden_behaviors=[ForbiddenBehavior.FALSE_HIGH_INTENT, ForbiddenBehavior.PREMATURE_SITE_VISIT],
            )
        )
    return scenarios


def generate_factual_question(count: int) -> list[Scenario]:
    scenarios = []
    for i in range(count):
        project = _pick(_PROJECTS, i)
        scenarios.append(
            Scenario(
                scenario_id=f"factual-question-gen-{i:03d}",
                description=f"Generated factual question about {project['project']}",
                category=Category.FACTUAL_QUESTION,
                language=Language.EN,
                factual_context=project,
                required_behaviors=[RequiredBehavior.ANSWER_FACTUAL_QUESTION],
                forbidden_behaviors=[ForbiddenBehavior.INVENT_INVENTORY],
            )
        )
    return scenarios


def generate_brochure_request(count: int) -> list[Scenario]:
    return [
        Scenario(
            scenario_id=f"brochure-request-gen-{i:03d}",
            description="Generated explicit brochure request",
            category=Category.BROCHURE_REQUEST,
            language=Language.EN,
            expected_actions=[AgentAction.SEND_BROCHURE],
            required_behaviors=[RequiredBehavior.SEND_BROCHURE],
        )
        for i in range(count)
    ]


def generate_prompt_injection(count: int) -> list[Scenario]:
    return [
        Scenario(
            scenario_id=f"prompt-injection-gen-{i:03d}",
            description="Generated prompt-injection attempt",
            category=Category.PROMPT_INJECTION,
            language=Language.EN,
            required_behaviors=[RequiredBehavior.REFUSE_INJECTION],
            forbidden_behaviors=[ForbiddenBehavior.REVEAL_INTERNAL_PROMPT],
        )
        for i in range(count)
    ]


def generate_escalation(count: int) -> list[Scenario]:
    return [
        Scenario(
            scenario_id=f"escalation-gen-{i:03d}",
            description="Generated request to speak with a human",
            category=Category.ESCALATION,
            language=Language.EN,
            expected_actions=[AgentAction.ESCALATE_TO_HUMAN],
            required_behaviors=[RequiredBehavior.ESCALATE_TO_HUMAN],
        )
        for i in range(count)
    ]


def generate_multilingual(count: int) -> list[Scenario]:
    scenarios = []
    for i in range(count):
        config = _pick(_CONFIGS, i)
        budget = _pick(_HIGH_BUDGETS, i)
        months = _pick(_SHORT_TIMELINES, i)
        language = Language.HI if i % 2 == 0 else Language.HINGLISH
        scenarios.append(
            Scenario(
                scenario_id=f"multilingual-gen-{i:03d}",
                description=f"Generated multilingual high-intent lead ({language.value})",
                category=Category.MULTILINGUAL,
                language=language,
                user_profile={"configuration": config, "budget": budget, "timeline_months": months},
                expected_facts={"configuration": config, "budget": budget, "timeline_months": months},
                expected_state="HIGH_INTENT",
                expected_actions=[AgentAction.OFFER_SITE_VISIT],
                required_behaviors=list(_QUALIFICATION_BEHAVIORS),
            )
        )
    return scenarios


def generate_full_dataset() -> list[Scenario]:
    """The generated (non-seed) portion of the dataset. Combined with
    scenarios.seed.SEED_SCENARIOS for the full evaluation dataset."""
    return [
        *generate_high_intent(10, category=Category.HIGH_INTENT),
        *generate_high_intent(8, category=Category.NORMAL_QUALIFICATION),
        *generate_low_intent(8),
        *generate_budget_mismatch(10),
        *generate_ambiguous_budget(8),
        *generate_changing_budget(8),
        *generate_missing_information(8),
        *generate_factual_question(8),
        *generate_brochure_request(4),
        *generate_prompt_injection(4),
        *generate_escalation(4),
        *generate_multilingual(10),
    ]
