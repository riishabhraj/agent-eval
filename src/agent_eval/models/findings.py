from __future__ import annotations

from pydantic import BaseModel, Field

from agent_eval.models.enums import FindingType, Severity


class Evidence(BaseModel):
    turns: list[int] = Field(default_factory=list)
    detail: dict[str, str] = Field(default_factory=dict)


class Finding(BaseModel):
    type: FindingType
    severity: Severity
    message: str
    evidence: Evidence = Field(default_factory=Evidence)
