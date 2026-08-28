"""End-to-end experiment test: run AgentEval and the baseline over the full 100
scenario dataset and check the headline comparison holds. Numbers are re-derived,
not hard-coded to a fragile exact value, except where a result is expected to be a
clean ceiling (AgentEval's precision/recall on its own designed-for failure set).
"""

from agent_eval.experiment import confusion, run_experiment
from agent_eval.scenarios.generator import generate_full_dataset
from agent_eval.scenarios.seed import DEMO_AGENT_CONFIG, SEED_SCENARIOS


def test_agenteval_outperforms_baseline_on_full_dataset():
    scenarios = [*SEED_SCENARIOS, *generate_full_dataset()]
    result = run_experiment(scenarios, DEMO_AGENT_CONFIG)

    baseline_counts = confusion(result.baseline_verdicts)
    agenteval_counts = confusion(result.agenteval_verdicts)

    assert agenteval_counts.accuracy > baseline_counts.accuracy
    assert agenteval_counts.recall > baseline_counts.recall
    assert agenteval_counts.f1 > baseline_counts.f1

    # AgentEval was built to detect exactly the failure modes the simulator injects,
    # so near-total accuracy here is expected — this is a closed-loop correctness
    # check on the evaluator's own design, not evidence it would generalize to
    # unseen real-world phrasing (see docs/architecture.md limitations).
    assert agenteval_counts.fp == 0
    assert agenteval_counts.accuracy >= 0.95

    # The baseline is a real, weaker judge, not a strawman: it should still catch
    # the more obvious problems (its precision stays high) while missing the
    # majority of failures it structurally cannot see (low recall).
    assert 0.3 < baseline_counts.recall < 0.7
    assert baseline_counts.precision > 0.8
