from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import pytest

from repopilot.artifact_models import ArtifactInventory, ArtifactPin
from repopilot.artifact_resolver import resolve_artifacts
from repopilot.environment_inspector import save_environment
from repopilot.environment_models import EnvironmentProfile, GPUProfile, SoftwareVersion
from repopilot.extract import Extractor
from repopilot.feasibility_engine import evaluate_feasibility
from repopilot.feasibility_models import FeasibilityReport, RequirementsManifest, ReviewedStage
from repopilot.models import RepositoryProfile
from repopilot.stage_analyzer import analyze_stages


URL = "https://github.com/example/project"
COMMIT = "7" * 40
GIB = 1024**3


def repository(readme, pyproject=None):
    profile = RepositoryProfile(repository_url=URL, commit=COMMIT, requested_ref="main")
    Extractor(profile, "README.md", readme).scan("readme")
    if pyproject:
        Extractor(profile, "pyproject.toml", pyproject).scan("pyproject.toml")
    return profile, analyze_stages(profile)


def device(device_id="local", *, ram=16 * GIB, python="3.12.2", gpus=None):
    return EnvironmentProfile(
        device_id=device_id, device_type="local" if device_id == "local" else "ssh",
        memory_total_bytes=ram, gpus=gpus or [], gpu_status="detected" if gpus is not None else "unknown",
        software={
            "python": SoftwareVersion(status="detected", version=python),
            "pytorch": SoftwareVersion(status="detected", version="2.4.0+cu124"),
        },
    )


def gpu(name, gib, free=None, source="nvidia-smi", memory_type="dedicated"):
    return GPUProfile(name=name, source=source, memory_type=memory_type,
                      memory_total_bytes=gib * GIB if gib else None,
                      memory_free_bytes=free * GIB if free else None)


def reviewed(dag):
    # Reviewed coverage is always an explicit input, scoped to the selected stages.
    return RequirementsManifest(repository_url=URL, commit=COMMIT, stages=[
        ReviewedStage(stage_id=stage.stage_id, coverage_evidence=stage.evidence) for stage in dag.stages
    ])


def test_device_outcomes_distinguish_capacity_version_and_unknown():
    profile, dag = repository("""## Inference
Minimum RAM: 8 GiB
Requires Python >=3.10,<3.13
python predict.py
""")
    resolution = resolve_artifacts(profile, dag)
    devices = [
        device(),
        device("old-python", python="3.9.5"),
        device("low-ram", ram=4 * GIB),
        device("unknown-ram", ram=None),
    ]
    report = evaluate_feasibility(profile, resolution, devices, requirements_manifest=reviewed(dag))
    assert {item.device_id: item.outcome for item in report.devices} == {
        "local": "supported", "old-python": "software_missing",
        "low-ram": "hardware_insufficient", "unknown-ram": "unknown",
    }
    ram = report.stage_requirements[0].requirements[0]
    assert ram.minimum == 8 * GIB
    assert ram.basis == "documented_minimum"
    assert ram.evidence.url.endswith("#L2")
    assert FeasibilityReport.model_validate_json(report.model_dump_json()) == report


def test_training_reference_is_never_a_minimum_and_incomplete_coverage_stays_unknown():
    profile, dag = repository("""## Training
Training used 8 A100 GPUs.
Requires at least 4 GiB RAM.
python train.py
## Inference
python predict.py
""")
    report = evaluate_feasibility(profile, resolve_artifacts(profile, dag), [device()])
    train, infer = report.stage_requirements
    assert [item.metric for item in train.requirements] == ["ram_bytes"]
    assert train.reference_evidence[0].value == "Training used 8 A100 GPUs."
    assert infer.requirements == []
    assert all(stage.outcome == "unknown" for stage in report.devices[0].stages)


def test_gpu_count_and_vram_must_hold_for_the_same_devices():
    profile, dag = repository("""## Training
Minimum GPUs: 2
Minimum VRAM: 8 GiB per GPU
Requires an NVIDIA GPU.
python train.py
""")
    devices = [
        device("mixed", gpus=[gpu("NVIDIA test", 16), gpu("NVIDIA old", 6)]),
        device("large", gpus=[gpu("NVIDIA test", 16), gpu("NVIDIA other", 8)]),
        device("unified", gpus=[gpu("Apple M5", None, source="system_profiler", memory_type="unified")]),
        device("partial", gpus=[gpu("NVIDIA test", 16), gpu("NVIDIA other", None)]),
        device("busy", gpus=[gpu("NVIDIA test", 16, free=7), gpu("NVIDIA other", 8, free=2)]),
    ]
    report = evaluate_feasibility(profile, resolve_artifacts(profile, dag), devices,
                                  requirements_manifest=reviewed(dag))
    assert [item.outcome for item in report.devices] == [
        "hardware_insufficient", "supported", "hardware_insufficient", "unknown", "unknown",
    ]
    check = report.devices[0].stages[0].checks[0]
    assert check.field == "qualifying_gpus"
    assert check.observed == 1
    assert {item.metric for item in check.requirements} == {"gpu_count", "gpu_vendor", "vram_per_gpu_bytes"}


def test_unified_ram_is_not_assumed_to_be_vram():
    profile, dag = repository("""## Inference
Minimum VRAM: 8 GiB
python predict.py
""")
    apple = device(gpus=[gpu("Apple M5", 16, source="system_profiler", memory_type="unified")])
    report = evaluate_feasibility(profile, resolve_artifacts(profile, dag), [apple],
                                  requirements_manifest=reviewed(dag))
    assert report.devices[0].stages[0].checks[0].status == "unknown"


def test_pruned_requirements_and_device_scoped_artifact_checks(tmp_path):
    profile, dag = repository("""## Training
Minimum GPUs: 8
python train.py --save-path model.pt
## Inference
Minimum RAM: 4 GiB
python predict.py --checkpoint model.pt
""")
    inference = next(stage for stage in dag.stages if stage.kind == "inference")
    blob = b"reviewed artifact fixture"
    (tmp_path / "model.pt").write_bytes(blob)
    inventory = ArtifactInventory(repository_url=URL, commit=COMMIT, pins=[
        ArtifactPin(consumer=inference.stage_id, input_path="model.pt",
                    sha256=sha256(blob).hexdigest(), compatibility_source="Pinned fixture release"),
    ])
    resolution = resolve_artifacts(profile, dag, [inference.stage_id], inventory=inventory, artifact_root=tmp_path)
    assert resolution.skipped_stages
    devices = [device(), device("other")]
    manifest = reviewed(resolution.remaining_dag)
    unbound = evaluate_feasibility(profile, resolution, devices, requirements_manifest=manifest)
    assert all(item.outcome == "unknown" for item in unbound.devices)
    report = evaluate_feasibility(profile, resolution, devices,
                                  artifact_device="local", requirements_manifest=manifest)
    assert [item.outcome for item in report.devices] == ["supported", "unknown"]
    assert [stage.stage_id for stage in report.stage_requirements] == [inference.stage_id]
    assert [req.metric for req in report.stage_requirements[0].requirements] == ["ram_bytes"]


def test_missing_input_counts_as_software_missing_when_bound(tmp_path):
    profile, dag = repository("""## Evaluation
Minimum RAM: 4 GiB
python evaluate.py --input-file predictions.json
""")
    resolution = resolve_artifacts(profile, dag, artifact_root=tmp_path)
    report = evaluate_feasibility(profile, resolution, [device()],
                                  artifact_device="local", requirements_manifest=reviewed(dag))
    assert report.devices[0].outcome == "software_missing"
    assert any(check.status == "unmet" and check.field == "predictions.json"
               for check in report.devices[0].stages[0].checks)


def test_repository_python_check_with_no_detected_stage():
    profile, dag = repository("# Packaging\n", '[project]\nrequires-python = ">=3.10,<3.13"\n')
    report = evaluate_feasibility(profile, resolve_artifacts(profile, dag), [device(python="3.14.7")])
    assert report.devices[0].outcome == "unknown"
    assert report.devices[0].stages == []
    assert report.devices[0].repository_checks[0].status == "unmet"


def test_wrong_commit_requirements_are_rejected():
    profile, dag = repository("# Inference\npython predict.py\n")
    manifest = reviewed(dag).model_copy(update={"commit": "8" * 40})
    with pytest.raises(ValueError, match="must match"):
        evaluate_feasibility(profile, resolve_artifacts(profile, dag), [device()], requirements_manifest=manifest)


def test_cuda_runtime_package_does_not_prove_toolkit_is_installed():
    profile, dag = repository("## Training\nRequires CUDA Toolkit >=12.1\npython train.py\n")
    server = device()
    server.software["cuda_runtime_cu12"] = SoftwareVersion(status="detected", version="12.4.127")
    report = evaluate_feasibility(profile, resolve_artifacts(profile, dag), [server],
                                  requirements_manifest=reviewed(dag))
    check = report.devices[0].stages[0].checks[0]
    assert check.field == "cuda_toolkit"
    assert check.status == "unknown"
    assert check.verification_hint


def test_cli_reads_saved_reports_and_profiles(tmp_path):
    profile, dag = repository("""## Inference
Minimum RAM: 4 GiB
python predict.py
""")
    repo_path = tmp_path / "repo.json"
    repo_path.write_text(profile.model_dump_json(), encoding="utf-8")
    artifacts_path = tmp_path / "artifact.json"
    artifacts_path.write_text(resolve_artifacts(profile, dag).model_dump_json(), encoding="utf-8")
    manifest_path = tmp_path / "requirements.json"
    manifest_path.write_text(reviewed(dag).model_dump_json(), encoding="utf-8")
    inventory = tmp_path / "profiles"
    save_environment(device(), inventory)
    completed = subprocess.run([
        sys.executable, "-m", "repopilot.feasibility_engine", str(repo_path), str(inventory),
        "--artifacts", str(artifacts_path), "--requirements", str(manifest_path),
    ], cwd=Path(__file__).resolve().parents[1], check=True, capture_output=True)
    assert FeasibilityReport.model_validate_json(completed.stdout).devices[0].outcome == "supported"
