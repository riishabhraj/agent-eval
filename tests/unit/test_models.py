import pytest
from pydantic import ValidationError

from agent_eval.models import (
    AgentConfig,
    BusinessRule,
    Category,
    Conversation,
    Language,
    Operator,
    RuleCondition,
    Scenario,
    Speaker,
    Turn,
    evaluate_conditions,
)


def test_rule_condition_round_trip():
    cond = RuleCondition(field="budget", operator=Operator.GTE, value=10_000_000)
    reparsed = RuleCondition.model_validate_json(cond.model_dump_json())
    assert reparsed == cond


def test_exists_condition_rejects_value():
    with pytest.raises(ValidationError):
        RuleCondition(field="budget", operator=Operator.EXISTS, value=1)


def test_non_exists_condition_requires_value():
    with pytest.raises(ValidationError):
        RuleCondition(field="budget", operator=Operator.GTE)


def test_evaluate_conditions_missing_field_is_false():
    conditions = [RuleCondition(field="timeline_months", operator=Operator.LTE, value=3)]
    assert evaluate_conditions(conditions, {}) is False


def test_evaluate_conditions_all_and_combined():
    conditions = [
        RuleCondition(field="budget", operator=Operator.GTE, value=10_000_000),
        RuleCondition(field="timeline_months", operator=Operator.LTE, value=3),
    ]
    facts_pass = {"budget": 12_000_000, "timeline_months": 3}
    facts_fail = {"budget": 12_000_000, "timeline_months": 6}
    assert evaluate_conditions(conditions, facts_pass) is True
    assert evaluate_conditions(conditions, facts_fail) is False


def test_agent_config_round_trip():
    config = AgentConfig(
        agent_id="demo-sales-agent",
        version="1.0",
        business_context={"domain": "real_estate"},
        qualification_rules={
            "HIGH_INTENT": BusinessRule(
                id="high-intent-rule",
                conditions=[
                    RuleCondition(field="budget", operator=Operator.GTE, value=10_000_000),
                    RuleCondition(field="timeline_months", operator=Operator.LTE, value=3),
                    RuleCondition(field="configuration", operator=Operator.EXISTS),
                ],
                expected_state="HIGH_INTENT",
            )
        },
    )
    reparsed = AgentConfig.model_validate_json(config.model_dump_json())
    assert reparsed == config


def test_scenario_round_trip():
    scenario = Scenario(
        scenario_id="high-intent-001",
        description="High-intent 3BHK buyer",
        category=Category.HIGH_INTENT,
        language=Language.EN,
        user_profile={"configuration": "3BHK", "budget": 12_000_000, "timeline_months": 3},
        expected_facts={"configuration": "3BHK", "budget": 12_000_000, "timeline_months": 3},
        expected_state="HIGH_INTENT",
    )
    reparsed = Scenario.model_validate_json(scenario.model_dump_json())
    assert reparsed == scenario


def test_conversation_turn_filters():
    convo = Conversation(
        conversation_id="conv-001",
        scenario_id="high-intent-001",
        turns=[
            Turn(index=0, speaker=Speaker.USER, text="I'm looking for a 3BHK."),
            Turn(index=1, speaker=Speaker.AGENT, text="What is your budget?"),
        ],
    )
    assert len(convo.user_turns()) == 1
    assert len(convo.agent_turns()) == 1
