"""Serializable requirements, per-device checks and feasibility reports."""
from datetime import datetime
from typing import Literal

from packaging.specifiers import SpecifierSet
from .decision_log import DecisionEvent
from pydantic import BaseModel, Field, computed_field, model_validator

from .artifact_models import ArtifactCheck, NeuroNetOutput
from .models import Evidence, Finding
from .stage_models import ReproductionDAG


Outcome = Literal["supported", "software_missing", "hardware_insufficient", "unknown"]
Metric = Literal[
    "physical_cores", "logical_cpus", "ram_bytes", "disk_available_bytes",
    "gpu_count", "gpu_vendor", "vram_per_gpu_bytes", "software_version",
]
GPUVendor = Literal["nvidia", "amd", "apple", "intel"]


class Requirement(BaseModel):
    metric: Metric
    basis: Literal["documented_minimum", "declared_requirement"]
    evidence: Evidence
    minimum: int | None = Field(default=None, gt=0)
    vendor: GPUVendor | None = None
    software: str | None = None
    specifier: str | None = None

    @model_validator(mode="after")
    def validate_threshold(self):
        if self.metric == "software_version":
            if self.minimum is not None or self.vendor is not None or not self.software or self.specifier is None:
                raise ValueError("Software requirements need a package or tool name and version specifier")
            SpecifierSet(self.specifier)
        elif self.metric == "gpu_vendor":
            if self.vendor is None or any(x is not None for x in (self.minimum, self.software, self.specifier)):
                raise ValueError("GPU vendor requirements need a vendor")
        elif self.minimum is None or any(x is not None for x in (self.vendor, self.software, self.specifier)):
            raise ValueError("Hardware requirements need a numeric minimum")
        return self


class ReviewedStage(BaseModel):
    stage_id: str
    requirements: list[Requirement] = Field(default_factory=list)
    coverage_evidence: Evidence | None = None


class RequirementsManifest(BaseModel):
    repository_url: str
    commit: str
    stages: list[ReviewedStage]


class StageRequirements(BaseModel):
    stage_id: str
    requirements: list[Requirement] = Field(default_factory=list)
    reference_evidence: list[Finding] = Field(default_factory=list)
    coverage_evidence: Evidence | None = None


class FeasibilityCheck(BaseModel):
    route_mode: Literal["automatic", "explicit", "default"] | None = None
    selected_backend: Literal["cuda", "mps", "cpu"] | None = None
    trace: list[Evidence] = Field(default_factory=list)
    required: bool | None = True
    bypass: Literal["not_established", "repository_branch", "verified_input"] = "not_established"
    porting_suggestion: str | None = None
    cost: str = "未量化"
    known_issue: str | None = None
    device_evidence: str | None = None
    artifact_evidence: ArtifactCheck | None = None
    category: Literal["hardware", "software", "artifact", "coverage"]
    field: str
    status: Literal["met", "unmet", "unknown"]
    detail: str
    verification_hint: str | None = None
    observed: str | int | None = None
    requirements: list[Requirement] = Field(default_factory=list)
    evidence: Evidence | None = None


class StaticAssessment(BaseModel):
    outcome: Outcome
    startup_validation: Literal["not_run"] = "not_run"
    target_validation: Literal["not_run"] = "not_run"

    @computed_field
    @property
    def static_verdict(self) -> str:
        return {"supported": "可进入验证", "unknown": "待确认"}.get(
            self.outcome, "当前设备或资源下这条路径阻塞")


class StageEvaluation(StaticAssessment):
    stage_id: str
    checks: list[FeasibilityCheck]


class DeviceEvaluation(StaticAssessment):
    skipped_stages: list[str] = Field(default_factory=list)
    neuronet_output: NeuroNetOutput | None = None

    @computed_field
    @property
    def retained_stages(self) -> list[str]:
        return [stage.stage_id for stage in self.stages]

    device_id: str
    observed_at: datetime | None = None
    stages: list[StageEvaluation]
    repository_checks: list[FeasibilityCheck] = Field(default_factory=list)


class FeasibilityReport(BaseModel):
    decision_log: list[DecisionEvent] = Field(default_factory=list)
    goal_summary: str | None = None
    neuronet_output: NeuroNetOutput | None = None
    schema_version: Literal["0.5"] = "0.5"
    repository_url: str
    commit: str
    target_stages: list[str]
    artifact_device: str | None = None
    skipped_stages: list[str] = Field(default_factory=list)
    artifact_load_validation: Literal["not_run"] = "not_run"
    remaining_dag: ReproductionDAG
    stage_requirements: list[StageRequirements]
    devices: list[DeviceEvaluation]
