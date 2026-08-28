"""Minimal file-based persistence for TestRuns. No database — a run is just a JSON
file named by its run_id. This is enough for the API's GET /runs/{run_id} to work
across process restarts without pulling in PostgreSQL, which the project scope
explicitly marks optional and unnecessary for the prototype."""

from __future__ import annotations

from pathlib import Path

from agent_eval.models.testrun import TestRun

DEFAULT_RUNS_DIR = Path("experiments/results/runs")


def save_run(run: TestRun, runs_dir: Path = DEFAULT_RUNS_DIR) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{run.run_id}.json"
    path.write_text(run.model_dump_json(indent=2))
    return path


def load_run(run_id: str, runs_dir: Path = DEFAULT_RUNS_DIR) -> TestRun | None:
    path = runs_dir / f"{run_id}.json"
    if not path.exists():
        return None
    return TestRun.model_validate_json(path.read_text())
