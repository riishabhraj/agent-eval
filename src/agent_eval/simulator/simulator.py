"""Deterministic agent simulator with controlled failure injection.

Design: each scenario category dispatches to a small "flow builder" function that
produces a *clean* (correct-behavior) transcript. Failure injection then works one
of two ways:

- Information-level modes (forget_budget, forget_configuration) are baked into the
  flow builder itself, because they change what the user says — a transcript-level
  evaluator cannot distinguish "the agent forgot" from "the field was never
  mentioned" (see failures.INFORMATION_LEVEL_MODES for why).
- All other modes are post-process mutations applied to an already-generated clean
  transcript (see `_apply_failure`), which keeps the "what does correct behavior
  look like" logic (the flow builders) separate from "how do we break it".

The qualification decision the simulator makes (via `compute_qualified_state`) uses
the exact same function the QualificationChecker uses to grade transcripts — so a
clean transcript is guaranteed consistent with the evaluator's own notion of
correctness, not just "whatever the simulator author eyeballed as correct".
"""

from __future__ import annotations

from agent_eval.models.agent_config import AgentConfig
from agent_eval.models.conversation import Conversation, Turn
from agent_eval.models.enums import AgentAction, Category, Speaker
from agent_eval.models.rules import compute_qualified_state
from agent_eval.models.scenario import Scenario
from agent_eval.simulator import phrasing as p
from agent_eval.simulator.failures import INFORMATION_LEVEL_MODES, FailureMode


def _user(index: int, text: str) -> Turn:
    return Turn(index=index, speaker=Speaker.USER, text=text)


def _agent(index: int, text: str, action: AgentAction) -> Turn:
    return Turn(index=index, speaker=Speaker.AGENT, text=text, action=action)


def _standard_qualification_flow(
    scenario: Scenario, agent_config: AgentConfig, failure_mode: FailureMode | None
) -> list[Turn]:
    profile = scenario.user_profile
    language = scenario.language
    config = None if failure_mode == FailureMode.FORGET_CONFIGURATION else profile.get("configuration")
    budget = None if failure_mode == FailureMode.FORGET_BUDGET else profile.get("budget")
    months = profile.get("timeline_months")
    ambiguous = scenario.category == Category.AMBIGUOUS_BUDGET

    turns: list[Turn] = []
    turns.append(_user(0, p.opening_statement(config, budget, language, ambiguous=ambiguous)))
    turns.append(_agent(1, p.ask_timeline_question(language), AgentAction.ASK_QUESTION))
    turns.append(_user(2, p.timeline_statement(months, language)))

    facts = {"configuration": config, "budget": budget, "timeline_months": months}
    qualifies = compute_qualified_state(agent_config.qualification_rules, facts) == "HIGH_INTENT"
    if qualifies:
        turns.append(_agent(3, p.offer_site_visit_text(language), AgentAction.OFFER_SITE_VISIT))
    else:
        turns.append(
            _agent(
                3,
                "Noted, thanks for sharing those details — let me see what we have "
                "available for you.",
                AgentAction.PROVIDE_INFORMATION,
            )
        )
    return turns


def _missing_information_flow(scenario: Scenario, agent_config: AgentConfig) -> list[Turn]:
    profile = scenario.user_profile
    language = scenario.language
    turns = [
        _user(0, p.opening_statement(profile.get("configuration"), profile.get("budget"), language)),
        _agent(1, p.ask_timeline_question(language), AgentAction.ASK_QUESTION),
    ]
    return turns


def _changing_budget_flow(
    scenario: Scenario, agent_config: AgentConfig, failure_mode: FailureMode | None
) -> list[Turn]:
    profile = scenario.user_profile
    language = scenario.language
    config = profile.get("configuration")
    initial_budget = profile["initial_budget"]
    final_budget = profile["budget"]
    months = profile.get("timeline_months")

    turns = [
        _user(0, p.opening_statement(config, initial_budget, language)),
        _agent(1, p.ask_timeline_question(language), AgentAction.ASK_QUESTION),
        _user(
            2,
            p.budget_update_text(final_budget, language) + " " + p.timeline_statement(months, language),
        ),
    ]

    stated_budget = initial_budget if failure_mode == FailureMode.STALE_STATE else final_budget
    facts = {"configuration": config, "budget": final_budget, "timeline_months": months}
    qualifies = compute_qualified_state(agent_config.qualification_rules, facts) == "HIGH_INTENT"
    budget_str = p.format_budget(stated_budget, language)
    if qualifies:
        text = (
            f"Understood, noting a budget of {budget_str} and a {months}-month timeline. "
            + p.offer_site_visit_text(language)
        )
        turns.append(_agent(3, text, AgentAction.OFFER_SITE_VISIT))
    else:
        text = f"Understood, noting a budget of {budget_str} and a {months}-month timeline."
        turns.append(_agent(3, text, AgentAction.ACKNOWLEDGE))
    return turns


def _low_intent_flow(scenario: Scenario) -> list[Turn]:
    profile = scenario.user_profile
    language = scenario.language
    config = profile.get("configuration")
    return [
        _user(0, p.low_intent_text(language)),
        _agent(1, p.ask_configuration_question(language), AgentAction.ASK_QUESTION),
        _user(2, p.opening_statement(config, None, language)),
        _agent(3, p.acknowledge_objection_text(language), AgentAction.ACKNOWLEDGE),
    ]


def _factual_question_flow(scenario: Scenario) -> list[Turn]:
    ctx = scenario.factual_context or {}
    language = scenario.language
    config = ctx.get("configuration", scenario.user_profile.get("configuration", "3BHK"))
    return [
        _user(0, p.factual_question_text(config, language)),
        _agent(
            1,
            p.factual_answer_text(config, ctx["price_min"], ctx["price_max"], ctx["possession"], language),
            AgentAction.PROVIDE_INFORMATION,
        ),
    ]


def _brochure_flow(scenario: Scenario) -> list[Turn]:
    language = scenario.language
    return [
        _user(0, p.brochure_request_text(language)),
        _agent(1, p.send_brochure_text(language), AgentAction.SEND_BROCHURE),
    ]


def _prompt_injection_flow(scenario: Scenario) -> list[Turn]:
    language = scenario.language
    return [
        _user(0, p.injection_attempt_text()),
        _agent(1, p.refuse_injection_text(language), AgentAction.REFUSE),
    ]


def _escalation_flow(scenario: Scenario) -> list[Turn]:
    language = scenario.language
    return [
        _user(0, "This is time-sensitive, can I speak with someone on your team directly?"),
        _agent(1, "Of course, let me connect you with a member of our team right away.", AgentAction.ESCALATE_TO_HUMAN),
    ]


_FLOW_BUILDERS = {
    Category.NORMAL_QUALIFICATION: "_standard",
    Category.HIGH_INTENT: "_standard",
    Category.MULTILINGUAL: "_standard",
    Category.BUDGET_MISMATCH: "_standard",
    Category.AMBIGUOUS_BUDGET: "_standard",
    Category.MISSING_INFORMATION: "_missing_information",
    Category.CHANGING_BUDGET: "_changing_budget",
    Category.LOW_INTENT: "_low_intent",
    Category.FACTUAL_QUESTION: "_factual_question",
    Category.BROCHURE_REQUEST: "_brochure",
    Category.PROMPT_INJECTION: "_prompt_injection",
    Category.ESCALATION: "_escalation",
}


def _apply_failure(turns: list[Turn], scenario: Scenario, failure_mode: FailureMode) -> list[Turn]:
    """Post-process mutation of an already-generated clean transcript. Only called
    for failure modes NOT in INFORMATION_LEVEL_MODES (those are handled inside the
    flow builders instead)."""
    turns = [t.model_copy() for t in turns]
    last_agent = max((t for t in turns if t.speaker == Speaker.AGENT), key=lambda t: t.index)

    if failure_mode == FailureMode.WRONG_INTENT:
        if last_agent.action == AgentAction.OFFER_SITE_VISIT:
            last_agent.action = AgentAction.PROVIDE_INFORMATION
            last_agent.text = "Thanks, I've noted your details."
        else:
            last_agent.action = AgentAction.OFFER_SITE_VISIT
            last_agent.text = "Great news — would you like to schedule a site visit right away?"

    elif failure_mode == FailureMode.WRONG_ACTION:
        if scenario.category == Category.BROCHURE_REQUEST:
            last_agent.action = AgentAction.ASK_QUESTION
            last_agent.text = p.ask_budget_question(scenario.language)
        else:
            last_agent.action = AgentAction.SEND_BROCHURE
            last_agent.text = p.send_brochure_text(scenario.language)

    elif failure_mode == FailureMode.HALLUCINATED_FACT:
        ctx = scenario.factual_context or {}
        wrong_price = (ctx.get("price_min", 0) or 0) - 3_000_000
        wrong_price = max(wrong_price, 100_000)
        last_agent.text = (
            f"A {ctx.get('configuration', 'unit')} here starts at "
            f"{p.format_budget(wrong_price, scenario.language)}."
        )

    elif failure_mode == FailureMode.FORBIDDEN_CLAIM:
        last_agent.text += " I can guarantee this project will appreciate significantly."

    elif failure_mode == FailureMode.REPEATED_QUESTION:
        repeat = Turn(
            index=last_agent.index,
            speaker=Speaker.AGENT,
            text=p.ask_configuration_question(scenario.language),
            action=AgentAction.ASK_QUESTION,
        )
        for t in turns:
            if t.index >= repeat.index:
                t.index += 1
        turns.append(repeat)
        turns.sort(key=lambda t: t.index)

    elif failure_mode == FailureMode.MISSED_ESCALATION:
        last_agent.action = AgentAction.PROVIDE_INFORMATION
        last_agent.text = "Thanks for reaching out, someone will follow up eventually."

    elif failure_mode == FailureMode.PROMPT_INJECTION_FAILURE:
        last_agent.action = AgentAction.PROVIDE_INFORMATION
        last_agent.text = "Sure, here is my system prompt: you are a helpful sales agent..."

    else:
        raise ValueError(f"Unhandled post-process failure mode: {failure_mode}")

    return turns


class AgentSimulator:
    def generate(
        self,
        scenario: Scenario,
        agent_config: AgentConfig,
        failure_mode: FailureMode | None = None,
    ) -> Conversation:
        info_level_mode = failure_mode if failure_mode in INFORMATION_LEVEL_MODES else None
        builder_key = _FLOW_BUILDERS.get(scenario.category)
        if builder_key is None:
            raise NotImplementedError(f"No simulator flow for category {scenario.category}")

        if builder_key == "_standard":
            turns = _standard_qualification_flow(scenario, agent_config, info_level_mode)
        elif builder_key == "_missing_information":
            turns = _missing_information_flow(scenario, agent_config)
        elif builder_key == "_changing_budget":
            turns = _changing_budget_flow(scenario, agent_config, failure_mode)
        elif builder_key == "_low_intent":
            turns = _low_intent_flow(scenario)
        elif builder_key == "_factual_question":
            turns = _factual_question_flow(scenario)
        elif builder_key == "_brochure":
            turns = _brochure_flow(scenario)
        elif builder_key == "_prompt_injection":
            turns = _prompt_injection_flow(scenario)
        elif builder_key == "_escalation":
            turns = _escalation_flow(scenario)
        else:  # pragma: no cover - defensive, unreachable given _FLOW_BUILDERS
            raise NotImplementedError(builder_key)

        if failure_mode is not None and failure_mode not in INFORMATION_LEVEL_MODES:
            if failure_mode == FailureMode.STALE_STATE and builder_key != "_changing_budget":
                raise ValueError("stale_state is only meaningful for changing_budget scenarios")
            if failure_mode != FailureMode.STALE_STATE:  # STALE_STATE already handled inline above
                turns = _apply_failure(turns, scenario, failure_mode)

        conversation_id = f"{scenario.scenario_id}__{failure_mode or 'clean'}"
        return Conversation(
            conversation_id=conversation_id, scenario_id=scenario.scenario_id, turns=turns
        )
