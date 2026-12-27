"""Device snapshots shared with the feasibility engine."""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field


DeviceType = Literal["local", "ssh", "web_terminal", "remote"]


class SoftwareVersion(BaseModel):
    status: Literal["detected", "not_found", "unknown"] = "unknown"
    version: str | None = None
    reported_version: str | None = None


class GPUProfile(BaseModel):
    name: str
    source: Literal["nvidia-smi", "system_profiler", "lspci"]
    cores: int | None = None
    memory_type: Literal["unified", "dedicated", "unknown"] = "unknown"
    memory_total_bytes: int | None = None
    memory_used_bytes: int | None = None
    memory_free_bytes: int | None = None
    utilization_pct: int | None = None
    driver_version: str | None = None


class EnvironmentProfile(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    schema_version: Literal["0.4"] = "0.4"
    device_id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")
    device_type: DeviceType
    observed_at: datetime | None = None
    os: str | None = None
    os_version: str | None = None
    kernel: str | None = None
    architecture: str | None = None
    cpu_model: str | None = None
    physical_core_count: int | None = None
    logical_cpu_count: int | None = None
    memory_total_bytes: int | None = None
    memory_available_bytes: int | None = None
    disk_total_bytes: int | None = None
    disk_available_bytes: int | None = None
    disk_scope: Literal["probe_working_directory"] = "probe_working_directory"
    disk_target: str | None = None
    # False is an observed negative. None means no reliable observation.
    pytorch: bool | None = Field(default=None, strict=True)
    cuda: bool | None = Field(default=None, strict=True)
    mps: bool | None = Field(default=None, strict=True)
    modules: dict[str, bool | None] = Field(default_factory=dict)
    evidence: dict[str, str] = Field(default_factory=dict)
    gpus: list[GPUProfile] = Field(default_factory=list)
    gpu_status: Literal["detected", "unknown"] = "unknown"
    software: dict[str, SoftwareVersion] = Field(default_factory=dict)

    @computed_field
    @property
    def gpu_count(self) -> int | None:
        return len(self.gpus) if self.gpu_status == "detected" else None

    @computed_field
    @property
    def unknown_fields(self) -> list[str]:
        fields = [
            name for name in (
                "cuda", "mps", "pytorch", "observed_at", "os", "os_version", "kernel", "architecture", "cpu_model",
                "physical_core_count", "logical_cpu_count", "memory_total_bytes", "memory_available_bytes",
                "disk_total_bytes", "disk_available_bytes", "gpu_count",
            )
            if getattr(self, name) is None
        ]
        fields.extend(f"software.{name}" for name, tool in self.software.items() if tool.status == "unknown")
        for index, gpu in enumerate(self.gpus):
            fields.extend(
                f"gpus.{index}.{name}" for name in
                ("memory_total_bytes", "memory_used_bytes", "memory_free_bytes", "utilization_pct", "driver_version")
                if getattr(gpu, name) is None
            )
        return fields
