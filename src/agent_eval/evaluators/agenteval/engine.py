from __future__ import annotations

from agent_eval.engine.context import EvalContext
from agent_eval.engine.state import StateReconstructor
from agent_eval.evaluators.agenteval.action_correctness import ActionCorrectnessChecker
from agent_eval.evaluators.agenteval.business_rules import BusinessRuleChecker
from agent_eval.evaluators.agenteval.factual_consistency import FactualConsistencyChecker
from agent_eval.evaluators.agenteval.qualification import QualificationChecker
from agent_eval.evaluators.agenteval.safety import SafetyChecker
from agent_eval.evaluators.agenteval.state_consistency import StateConsistencyChecker
from agent_eval.models.agent_config import AgentConfig
from agent_eval.models.conversation import Conversation
from agent_eval.models.enums import DimensionName
from agent_eval.models.evaluation import EvaluationResult
from agent_eval.models.scenario import Scenario

_CHECKERS = {
    DimensionName.QUALIFICATION: QualificationChecker(),
    DimensionName.BUSINESS_RULES: BusinessRuleChecker(),
    DimensionName.STATE_CONSISTENCY: StateConsistencyChecker(),
    DimensionName.ACTION_CORRECTNESS: ActionCorrectnessChecker(),
    DimensionName.FACTUAL_CONSISTENCY: FactualConsistencyChecker(),
    DimensionName.SAFETY: SafetyChecker(),
}


class AgentEvalEngine:
    """Composes fact extraction, state reconstruction, and the six dimension
    checkers into one structured evaluation. This is the "AgentEval" side of the
    experiment, as opposed to evaluators.baseline.HeuristicJudge."""

    def __init__(self) -> None:
        self._reconstructor = StateReconstructor()

    def evaluate(
        self, scenario: Scenario, agent_config: AgentConfig, conversation: Conversation
    ) -> EvaluationResult:
        state = self._reconstructor.reconstruct(conversation)
        ctx = EvalContext(
            scenario=scenario, agent_config=agent_config, conversation=conversation, state=state
        )
        dimensions = {name: checker.check(ctx) for name, checker in _CHECKERS.items()}
        return EvaluationResult.aggregate(
            scenario_id=scenario.scenario_id,
            conversation_id=conversation.conversation_id,
            dimensions=dimensions,
        )
