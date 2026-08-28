from __future__ import annotations

from pydantic import BaseModel, Field


class ScenarioRunResult(BaseModel):
    scenario_id: str
    category: str
    result: str  # "PASS" or "FAIL"


class TestRun(BaseModel):
    run_id: str
    agent_version: str
    results: list[ScenarioRunResult] = Field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.result == "PASS")

    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if r.result == "FAIL")

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total else 0.0
