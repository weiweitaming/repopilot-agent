"""Versioned JSON contract between repository and stage analysis."""
from typing import Literal

from .decision_log import DecisionEvent
from pydantic import BaseModel, Field


Kind = Literal["project_type", "dependency", "python", "entrypoint", "command",
               "software", "hardware", "weights", "dataset", "cache", "configuration"]


class Evidence(BaseModel):
    path: str
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    commit: str
    text: str
    url: str


class Finding(BaseModel):
    kind: Kind
    value: str
    scope: str
    basis: Literal["declaration", "mention"]
    verification: Literal["static_only"] = "static_only"
    evidence: Evidence
    section: Evidence | None = None


class SourceFile(BaseModel):
    path: str
    blob: str
    size: int


class StartupFact(BaseModel):
    cpu_option: str | None = None
    input_option: str | None = None
    trace: list[Evidence] = Field(default_factory=list)
    kind: Literal["cli_backend", "guarded_route", "automatic_route", "explicit_route", "default_backend", "checkpoint_output", "input", "module", "backend", "unresolved", "alternative"]
    value: str
    evidence: Evidence


class RepositoryProfile(BaseModel):
    training_review: DecisionEvent | None = None
    training_titles: dict[str, str] = Field(default_factory=dict)
    training_shortlist: list[str] = Field(default_factory=list)
    training_match: Literal["path", "model"] | None = None
    entry_hints: dict[str, str] = Field(default_factory=dict)
    suggested_stage_id: str | None = None
    reviewed_stage_id: str | None = None
    tool_events: list[DecisionEvent] = Field(default_factory=list)
    schema_version: Literal["0.1"] = "0.1"
    repository_url: str
    requested_ref: str
    commit: str
    command_paths: dict[str, str | None] = Field(default_factory=dict)
    files_read: list[SourceFile] = Field(default_factory=list)
    skipped: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    startup: dict[str, list[StartupFact]] = Field(default_factory=dict)
    findings: list[Finding] = Field(default_factory=list)
