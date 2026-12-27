"""Reproduction DAG schema and its structural invariants."""
from graphlib import TopologicalSorter
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from .models import Evidence, Finding


StageKind = Literal[
    "data_acquisition", "data_preparation", "precomputation", "training",
    "weight_acquisition", "inference", "evaluation", "smoke_test",
]


class ArtifactReference(BaseModel):
    save_evidence: Evidence | None = None
    path: str
    option: str
    evidence: Evidence


class ReproductionStage(BaseModel):
    stage_id: str
    kind: StageKind
    entrypoint: str
    discovery: Literal["documented_command", "script_entrypoint", "console_usage", "model_candidate"]
    command: str | None = None
    evidence: Evidence
    section: Evidence | None = None
    inputs: list[ArtifactReference] = Field(default_factory=list)
    outputs: list[ArtifactReference] = Field(default_factory=list)
    resource_evidence: list[Finding] = Field(default_factory=list)

    @property
    def uses_python(self) -> bool:
        return self.entrypoint.endswith(".py") or self.discovery == "console_usage"


class StageDependency(BaseModel):
    producer: str
    consumer: str
    artifact: str
    basis: Literal["matching_artifact_path"] = "matching_artifact_path"
    save_evidence: Evidence | None = None
    output_evidence: Evidence
    input_evidence: Evidence


class ReproductionDAG(BaseModel):
    schema_version: Literal["0.2"] = "0.2"
    repository_url: str
    commit: str
    stages: list[ReproductionStage] = Field(default_factory=list)
    dependencies: list[StageDependency] = Field(default_factory=list)
    unassigned_resource_evidence: list[Finding] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_graph(self):
        graph = {stage.stage_id: set() for stage in self.stages}
        if len(graph) != len(self.stages):
            raise ValueError("Duplicate stage IDs")
        for edge in self.dependencies:
            if edge.producer not in graph or edge.consumer not in graph:
                raise ValueError("Dependency refers to an unknown stage")
            graph[edge.consumer].add(edge.producer)
        tuple(TopologicalSorter(graph).static_order())
        return self
