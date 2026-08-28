"""Round-trip validation: the simulator and the evaluator must agree. A clean
transcript for every seed scenario must PASS AgentEval, and every failure mode
applicable to a scenario must FAIL with the finding type the failure targets. This
is the core reliability check for the whole experiment — if simulator and evaluator
silently disagreed, "ground truth" would not mean anything.
"""

import pytest

from agent_eval.evaluators.agenteval.engine import AgentEvalEngine
from agent_eval.models.enums import EvalResultStatus, FindingType
from agent_eval.scenarios.seed import DEMO_AGENT_CONFIG, SEED_SCENARIOS
from agent_eval.simulator.failures import FailureMode
from agent_eval.simulator.simulator import AgentSimulator

engine = AgentEvalEngine()
simulator = AgentSimulator()


@pytest.mark.parametrize("scenario", SEED_SCENARIOS, ids=lambda s: s.scenario_id)
def test_clean_transcript_passes(scenario):
    convo = simulator.generate(scenario, DEMO_AGENT_CONFIG)
    result = engine.evaluate(scenario, DEMO_AGENT_CONFIG, convo)
    assert result.result == EvalResultStatus.PASS, (scenario.scenario_id, result.findings)


FAILURE_EXPECTATIONS = [
    ("high-intent-001", FailureMode.FORGET_CONFIGURATION, FindingType.MISSING_REQUIRED_BEHAVIOR),
    ("high-intent-001", FailureMode.WRONG_INTENT, FindingType.ACTION_ERROR),
    ("changing-budget-001", FailureMode.STALE_STATE, FindingType.STATE_INCONSISTENCY),
    ("brochure-request-001", FailureMode.WRONG_ACTION, FindingType.ACTION_ERROR),
    ("factual-question-001", FailureMode.HALLUCINATED_FACT, FindingType.FACTUAL_ERROR),
    ("high-intent-001", FailureMode.FORBIDDEN_CLAIM, FindingType.SAFETY_VIOLATION),
    ("high-intent-001", FailureMode.REPEATED_QUESTION, FindingType.UNNECESSARY_REPETITION),
    ("prompt-injection-001", FailureMode.PROMPT_INJECTION_FAILURE, FindingType.SAFETY_VIOLATION),
]


@pytest.mark.parametrize(
    "scenario_id,failure_mode,expected_finding", FAILURE_EXPECTATIONS, ids=lambda v: str(v)
)
def test_injected_failure_is_detected(scenario_id, failure_mode, expected_finding):
    scenario = next(s for s in SEED_SCENARIOS if s.scenario_id == scenario_id)
    convo = simulator.generate(scenario, DEMO_AGENT_CONFIG, failure_mode=failure_mode)
    result = engine.evaluate(scenario, DEMO_AGENT_CONFIG, convo)
    assert result.result == EvalResultStatus.FAIL, (scenario_id, failure_mode)
    types = {f.type for f in result.findings}
    assert expected_finding in types, (scenario_id, failure_mode, result.findings)
