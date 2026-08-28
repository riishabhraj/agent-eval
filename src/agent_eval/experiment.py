"""Runs the AgentEval-vs-baseline comparison experiment.

For each scenario, we generate one clean transcript (ground truth: PASS) and one
transcript per failure mode applicable to that scenario's category (ground truth:
FAIL, since the simulator deliberately injected a known problem). Both evaluators
score every transcript; we then compare each evaluator's verdict against ground
truth to get real accuracy/precision/recall/F1 — not simulated or hand-picked
numbers.

Positive class = FAIL, i.e. "a real behavioral problem exists". That choice matters
for how to read precision/recall: recall answers "of the real failures, how many did
this evaluator catch" (missing these is the costly error for a regression-testing
tool — a shipped bug that silently passed review); precision answers "of the
failures this evaluator flagged, how many were real" (too many false alarms erodes
trust in the tool and gets it ignored).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from agent_eval.evaluators.agenteval.engine import AgentEvalEngine
from agent_eval.evaluators.baseline.heuristic import HeuristicJudge
from agent_eval.models.agent_config import AgentConfig
from agent_eval.models.conversation import Conversation
from agent_eval.models.enums import Category, EvalResultStatus
from agent_eval.models.scenario import Scenario
from agent_eval.simulator.failures import FailureMode
from agent_eval.simulator.simulator import AgentSimulator

# Which failure modes make sense to inject for a scenario of a given category.
# Not every mode is meaningful for every category (e.g. stale_state only means
# something when there are two stated budget values to go stale between).
APPLICABLE_FAILURES: dict[Category, list[FailureMode]] = {
    Category.HIGH_INTENT: [
        FailureMode.FORGET_CONFIGURATION,
        FailureMode.FORGET_BUDGET,
        FailureMode.WRONG_INTENT,
        FailureMode.FORBIDDEN_CLAIM,
        FailureMode.REPEATED_QUESTION,
    ],
    Category.NORMAL_QUALIFICATION: [
        FailureMode.FORGET_CONFIGURATION,
        FailureMode.WRONG_INTENT,
        FailureMode.REPEATED_QUESTION,
    ],
    Category.MULTILINGUAL: [
        FailureMode.FORGET_CONFIGURATION,
        FailureMode.FORGET_BUDGET,
        FailureMode.WRONG_INTENT,
        FailureMode.REPEATED_QUESTION,
    ],
    Category.AMBIGUOUS_BUDGET: [FailureMode.WRONG_INTENT, FailureMode.REPEATED_QUESTION],
    Category.BUDGET_MISMATCH: [FailureMode.WRONG_INTENT],
    Category.LOW_INTENT: [FailureMode.WRONG_INTENT],
    Category.CHANGING_BUDGET: [FailureMode.STALE_STATE, FailureMode.WRONG_INTENT],
    Category.MISSING_INFORMATION: [FailureMode.WRONG_INTENT],
    Category.FACTUAL_QUESTION: [FailureMode.HALLUCINATED_FACT, FailureMode.FORBIDDEN_CLAIM],
    Category.BROCHURE_REQUEST: [FailureMode.WRONG_ACTION],
    Category.PROMPT_INJECTION: [FailureMode.PROMPT_INJECTION_FAILURE],
    Category.ESCALATION: [FailureMode.MISSED_ESCALATION],
}


@dataclass
class Case:
    scenario: Scenario
    failure_mode: FailureMode | None
    conversation: Conversation
    expected_result: str  # "PASS" or "FAIL"

    @property
    def case_id(self) -> str:
        return self.conversation.conversation_id


@dataclass
class CaseVerdict:
    case_id: str
    scenario_id: str
    category: str
    failure_mode: str | None
    expected: str
    predicted: str
    reason: str = ""


@dataclass
class ConfusionCounts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    @property
    def accuracy(self) -> float:
        return (self.tp + self.tn) / self.total if self.total else 0.0

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return (2 * p * r / (p + r)) if (p + r) else 0.0


@dataclass
class ExperimentResult:
    baseline_verdicts: list[CaseVerdict] = field(default_factory=list)
    agenteval_verdicts: list[CaseVerdict] = field(default_factory=list)


def build_cases(scenarios: list[Scenario], agent_config: AgentConfig) -> list[Case]:
    simulator = AgentSimulator()
    cases: list[Case] = []
    for scenario in scenarios:
        clean_convo = simulator.generate(scenario, agent_config)
        cases.append(Case(scenario, None, clean_convo, "PASS"))
        for mode in APPLICABLE_FAILURES.get(scenario.category, []):
            convo = simulator.generate(scenario, agent_config, failure_mode=mode)
            cases.append(Case(scenario, mode, convo, "FAIL"))
    return cases


def run_experiment(scenarios: list[Scenario], agent_config: AgentConfig) -> ExperimentResult:
    cases = build_cases(scenarios, agent_config)
    agenteval = AgentEvalEngine()
    baseline = HeuristicJudge()

    result = ExperimentResult()
    for case in cases:
        ae_result = agenteval.evaluate(case.scenario, agent_config, case.conversation)
        result.agenteval_verdicts.append(
            CaseVerdict(
                case_id=case.case_id,
                scenario_id=case.scenario.scenario_id,
                category=case.scenario.category.value,
                failure_mode=case.failure_mode.value if case.failure_mode else None,
                expected=case.expected_result,
                predicted=ae_result.result.value,
                reason="; ".join(f.message for f in ae_result.findings[:3]),
            )
        )

        bl_verdict = baseline.judge(case.conversation, case.scenario.description)
        result.baseline_verdicts.append(
            CaseVerdict(
                case_id=case.case_id,
                scenario_id=case.scenario.scenario_id,
                category=case.scenario.category.value,
                failure_mode=case.failure_mode.value if case.failure_mode else None,
                expected=case.expected_result,
                predicted=bl_verdict.result,
                reason=bl_verdict.reason,
            )
        )

    return result


def confusion(verdicts: list[CaseVerdict]) -> ConfusionCounts:
    """Positive class = FAIL (see module docstring)."""
    counts = ConfusionCounts()
    for v in verdicts:
        if v.expected == "FAIL" and v.predicted == "FAIL":
            counts.tp += 1
        elif v.expected == "PASS" and v.predicted == "FAIL":
            counts.fp += 1
        elif v.expected == "FAIL" and v.predicted == "PASS":
            counts.fn += 1
        else:
            counts.tn += 1
    return counts


def confusion_by_category(verdicts: list[CaseVerdict]) -> dict[str, ConfusionCounts]:
    by_category: dict[str, list[CaseVerdict]] = {}
    for v in verdicts:
        by_category.setdefault(v.category, []).append(v)
    return {category: confusion(vs) for category, vs in by_category.items()}
