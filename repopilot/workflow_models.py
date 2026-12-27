"""Inputs and human decisions for the RepoPilot workflow."""
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .artifact_models import ArtifactInventory
from .environment_models import EnvironmentProfile
from .feasibility_models import RequirementsManifest
from .github import canonical_url
from .intent import parse_intent


Goal = Literal["smoke", "inference", "evaluation", "training"]


class ProbeSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    device_id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")
    device_type: Literal["remote", "ssh", "web_terminal"] = "remote"
    output: str = Field(min_length=1, max_length=262144)


class TaskFields(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repository_url: str = Field(max_length=512)
    ref: str | None = Field(default=None, min_length=1, max_length=256)
    goal: Goal = "inference"
    goal_text: str | None = Field(default=None, min_length=1, max_length=300)
    input_kind: Literal["image", "video"] | None = None
    target_stage_id: str | None = Field(default=None, max_length=1024)
    device_ids: list[str] | None = Field(default=None, max_length=100)
    inspect_local: bool = True
    single_process: bool = False
    artifact_inventory: ArtifactInventory | None = None
    requirements: RequirementsManifest | None = None

    @field_validator("repository_url")
    @classmethod
    def valid_repository_url(cls, value: str) -> str:
        return canonical_url(value)


class TaskSubmission(TaskFields):
    use_intent_model: bool = False


class AnalysisRequest(TaskFields):
    allow_input_advice: bool = False
    # Persist only a checked action. Never call the model on graph resume.
    intent_action: Literal["image", "video", "evaluation", "smoke"] | None = None

    @property
    def intent(self):
        return parse_intent(self.goal_text, self.intent_action) if self.goal_text else None

    @model_validator(mode="after")
    def check_input_kind(self) -> Self:
        intent = self.intent
        if intent:
            if "goal" in self.model_fields_set and self.goal != intent.goal:
                raise ValueError("目标描述与所选阶段冲突，请统一后重试。")
            if intent.media and self.input_kind and intent.media != self.input_kind:
                raise ValueError("目标描述与所选输入类型冲突。")
            if intent.mac_only and any(d != "local" for d in self.device_ids or []):
                raise ValueError("仅本机 Mac 与其他设备选择冲突。")
            self.goal = intent.goal
            self.input_kind = self.input_kind or intent.media
        if self.input_kind and self.goal != "inference":
            raise ValueError("Input kind applies only to inference")
        return self

class ResumeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    interrupt_id: str = Field(min_length=1, max_length=128)
    action: Literal["select_stage", "supplement", "finish"]
    stage_id: str | None = Field(default=None, max_length=1024)
    probes: list[ProbeSubmission] = Field(default_factory=list, max_length=10)
    device_ids: list[str] = Field(default_factory=list, max_length=100)
    artifact_inventory: ArtifactInventory | None = None
    requirements: RequirementsManifest | None = None

    @model_validator(mode="after")
    def check_payload(self) -> Self:
        has_supplement = bool(self.probes or self.device_ids or self.artifact_inventory or self.requirements)
        if self.action == "select_stage" and (not self.stage_id or has_supplement):
            raise ValueError("Select exactly one stage")
        if self.action == "supplement" and (not has_supplement or self.stage_id):
            raise ValueError("Supply devices, artifact pins or reviewed requirements")
        if self.action == "finish" and (self.stage_id or has_supplement):
            raise ValueError("Finish takes no additional fields")
        return self


class WorkflowReply(BaseModel):
    action: Literal["select_stage", "supplement", "finish"]
    stage_id: str | None = None
    devices: list[EnvironmentProfile] = Field(default_factory=list)
    artifact_inventory: ArtifactInventory | None = None
    requirements: RequirementsManifest | None = None
