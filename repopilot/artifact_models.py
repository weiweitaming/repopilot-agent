"""Artifact discovery, local verification and reproduction pruning contracts."""
from typing import Literal

from pydantic import BaseModel, Field, StrictInt, computed_field

from .models import Evidence
from .stage_models import ReproductionDAG, StageDependency


class ArtifactCandidate(BaseModel):
    kind: Literal["weights", "dataset", "cache", "intermediate", "unknown"]
    description: str
    version: str | None = None
    source_url: str | None = None
    evidence: Evidence
    availability: Literal["unknown"] = "unknown"
    download_permission: Literal["unknown"] = "unknown"


class ArtifactPin(BaseModel):
    consumer: str
    input_path: str
    sha256: str = Field(pattern=r"^[0-9a-fA-F]{64}$")
    compatibility_source: str = Field(min_length=1)


class NeuroNetManifest(BaseModel):
    """Reviewed together for a single evaluation command at the inventory commit."""
    consumer: str
    files: dict[str, str] = Field(default_factory=dict)
    class_to_idx: dict[str, StrictInt] | None = None
    mapping_source: str = ""
    checkpoint_sha256: str | None = None
    compatibility_source: str = ""


class NeuroNetOutput(BaseModel):
    consumer: str
    structure_ok: bool = False
    manifest_ok: bool = False
    mapping_ok: bool = False
    checkpoint_ok: bool = False
    observed_mapping: dict[str, int] = Field(default_factory=dict)
    missing: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    mapping_source: str = ""
    compatibility_source: str = ""
    checkpoint_sha256: str | None = None
    file_count: int = 0

    @computed_field
    @property
    def reusable(self) -> bool:
        return self.structure_ok and self.manifest_ok and self.mapping_ok and self.checkpoint_ok


class ArtifactInventory(BaseModel):
    neuronet_output: NeuroNetManifest | None = None
    repository_url: str
    commit: str
    pins: list[ArtifactPin] = Field(default_factory=list)


class ArtifactCheck(BaseModel):
    consumer: str
    input_path: str
    status: Literal["verified", "missing", "digest_mismatch", "unverifiable", "unverified"]
    detail: str
    evidence: Evidence
    pin: ArtifactPin | None = None
    observed_sha256: str | None = None
    size_bytes: int | None = None


class ArtifactResolution(BaseModel):
    neuronet_output: NeuroNetOutput | None = None
    schema_version: Literal["0.3"] = "0.3"
    target_stages: list[str]
    candidates: list[ArtifactCandidate] = Field(default_factory=list)
    checks: list[ArtifactCheck] = Field(default_factory=list)
    satisfied_dependencies: list[StageDependency] = Field(default_factory=list)
    skipped_stages: list[str] = Field(default_factory=list)
    remaining_dag: ReproductionDAG
