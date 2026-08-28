import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_eval.api.main import app
from agent_eval.scenarios.seed import DEMO_AGENT_CONFIG, SEED_SCENARIOS
from agent_eval.simulator.simulator import AgentSimulator

client = TestClient(app)


@pytest.fixture(autouse=True)
def _clean_runs_dir():
    runs_dir = Path("experiments/results/runs")
    yield
    if runs_dir.exists():
        shutil.rmtree(runs_dir)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_evaluate_endpoint():
    scenario = next(s for s in SEED_SCENARIOS if s.scenario_id == "high-intent-001")
    convo = AgentSimulator().generate(scenario, DEMO_AGENT_CONFIG)
    response = client.post(
        "/evaluate",
        json={"scenario": scenario.model_dump(mode="json"), "transcript": convo.model_dump(mode="json")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["result"] == "PASS"


def test_run_and_retrieve():
    response = client.post("/evaluate/run", json={"run_id": "api-test-run", "agent_version": "1.0"})
    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) == len(SEED_SCENARIOS)
    assert all(r["result"] == "PASS" for r in results)

    fetched = client.get("/runs/api-test-run")
    assert fetched.status_code == 200
    assert fetched.json()["run_id"] == "api-test-run"


def test_get_missing_run_returns_404():
    response = client.get("/runs/does-not-exist")
    assert response.status_code == 404
