from agent_eval.evaluators.agenteval.engine import AgentEvalEngine
from agent_eval.models.enums import EvalResultStatus
from agent_eval.scenarios.generator import generate_full_dataset
from agent_eval.scenarios.seed import DEMO_AGENT_CONFIG, SEED_SCENARIOS
from agent_eval.simulator.simulator import AgentSimulator

engine = AgentEvalEngine()
simulator = AgentSimulator()


def test_generated_scenario_ids_are_unique():
    scenarios = generate_full_dataset()
    ids = [s.scenario_id for s in scenarios]
    assert len(ids) == len(set(ids))


def test_full_dataset_is_100_scenarios():
    assert len(generate_full_dataset()) + len(SEED_SCENARIOS) == 100


def test_all_generated_clean_transcripts_pass():
    failures = []
    for scenario in generate_full_dataset():
        convo = simulator.generate(scenario, DEMO_AGENT_CONFIG)
        result = engine.evaluate(scenario, DEMO_AGENT_CONFIG, convo)
        if result.result != EvalResultStatus.PASS:
            failures.append((scenario.scenario_id, result.findings))
    assert not failures, failures
