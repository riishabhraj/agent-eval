"""Minimal API wrapping the same core operations as the CLI. The CLI is the primary
interface for this project (see docs/architecture.md); this exists to satisfy the
"can this run as a service" checklist item without duplicating logic — every
endpoint here is a thin wrapper over agent_eval.evaluators / agent_eval.regression.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from agent_eval.evaluators.agenteval.engine import AgentEvalEngine
from agent_eval.models.agent_config import AgentConfig
from agent_eval.models.conversation import Conversation
from agent_eval.models.evaluation import EvaluationResult
from agent_eval.models.scenario import Scenario
from agent_eval.models.testrun import TestRun
from agent_eval.regression import run_test_suite
from agent_eval.scenarios.seed import DEMO_AGENT_CONFIG, SEED_SCENARIOS
from agent_eval.storage.file_store import load_run, save_run

app = FastAPI(
    title="AgentEval API",
    description="Scenario-driven regression testing for AI sales agents.",
)

_engine = AgentEvalEngine()


class EvaluateRequest(BaseModel):
    scenario: Scenario
    transcript: Conversation
    agent_config: AgentConfig | None = None


class RunRequest(BaseModel):
    run_id: str
    agent_version: str = "1.0"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/evaluate", response_model=EvaluationResult)
def evaluate(request: EvaluateRequest) -> EvaluationResult:
    agent_config = request.agent_config or DEMO_AGENT_CONFIG
    return _engine.evaluate(request.scenario, agent_config, request.transcript)


@app.post("/evaluate/run", response_model=TestRun)
def evaluate_run(request: RunRequest) -> TestRun:
    """Runs the seed scenario suite (clean transcripts) and persists the result so
    it can be retrieved later via GET /runs/{run_id}."""
    test_run = run_test_suite(request.run_id, request.agent_version, SEED_SCENARIOS, DEMO_AGENT_CONFIG)
    save_run(test_run)
    return test_run


@app.get("/runs/{run_id}", response_model=TestRun)
def get_run(run_id: str) -> TestRun:
    test_run = load_run(run_id)
    if test_run is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    return test_run
