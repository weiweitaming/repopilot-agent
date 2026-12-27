from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import pytest

from repopilot.artifact_models import ArtifactInventory, ArtifactPin, ArtifactResolution
from repopilot.artifact_resolver import resolve_artifacts
from repopilot.extract import Extractor
from repopilot.models import RepositoryProfile
from repopilot.stage_analyzer import analyze_stages


REPO = "https://github.com/example/pipeline"
COMMIT = "1" * 40
MODEL = b"example checkpoint bytes"


@pytest.fixture
def pipeline():
    profile = RepositoryProfile(repository_url=REPO, commit=COMMIT, requested_ref="main")
    Extractor(profile, "README.md", """## Data
Dataset: https://huggingface.co/datasets/example/data
Cached features supplied separately.
python prepare.py --output-file data/features.bin
## Training
python train.py --features data/features.bin --save-path model.pt --output-file labels.json
## Inference
Weights: https://github.com/example/pipeline/releases/download/v1/model.pt
python predict.py --checkpoint model.pt
## Evaluation
python evaluate.py --checkpoint model.pt --input-file labels.json
""").scan("readme")
    dag = analyze_stages(profile)
    ids = {stage.kind: stage.stage_id for stage in dag.stages}
    return profile, dag, ids


def inventory(consumer, *, digest=None, input_path="model.pt", commit=COMMIT):
    return ArtifactInventory(repository_url=REPO, commit=commit, pins=[
        ArtifactPin(
            consumer=consumer, input_path=input_path, sha256=digest or sha256(MODEL).hexdigest(),
            compatibility_source="Pinned release manifest for this inference input",
        ),
    ])


def test_verified_weights_prune_training_and_data_preparation(tmp_path, pipeline):
    profile, dag, ids = pipeline
    (tmp_path / "model.pt").write_bytes(MODEL)
    report = resolve_artifacts(
        profile, dag, [ids["inference"]], inventory=inventory(ids["inference"]), artifact_root=tmp_path,
    )

    assert [stage.kind for stage in report.remaining_dag.stages] == ["inference"]
    assert report.skipped_stages == [ids["data_preparation"], ids["training"]]
    assert [edge.artifact for edge in report.satisfied_dependencies] == ["model.pt"]
    assert not report.remaining_dag.dependencies
    verified = next(item for item in report.checks if item.status == "verified")
    assert verified.pin.compatibility_source
    assert verified.observed_sha256 == sha256(MODEL).hexdigest()
    assert verified.size_bytes == len(MODEL)
    assert len(dag.stages) == 4
    assert ArtifactResolution.model_validate_json(report.model_dump_json()) == report


def test_producer_remains_if_another_output_is_required(tmp_path, pipeline):
    profile, dag, ids = pipeline
    (tmp_path / "model.pt").write_bytes(MODEL)
    report = resolve_artifacts(
        profile, dag, [ids["evaluation"]], inventory=inventory(ids["evaluation"]), artifact_root=tmp_path,
    )
    assert len(report.remaining_dag.stages) == 3
    assert {edge.artifact for edge in report.remaining_dag.dependencies} == {"model.pt", "labels.json", "data/features.bin"}
    assert not report.satisfied_dependencies
    assert not report.skipped_stages


@pytest.mark.parametrize("case,status", [
    ("unbound", "unverified"),
    ("altered", "digest_mismatch"),
    ("missing", "missing"),
    ("directory", "unverifiable"),
    ("symlink", "unverifiable"),
])
def test_uncertain_input_preserves_producers(tmp_path, pipeline, case, status):
    profile, dag, ids = pipeline
    model = tmp_path / "model.pt"
    if case == "directory":
        model.mkdir()
    elif case == "symlink":
        target = tmp_path / "other.pt"
        target.write_bytes(MODEL)
        model.symlink_to(target)
    elif case != "missing":
        model.write_bytes(b"modified" if case == "altered" else MODEL)
    pins = None if case == "unbound" else inventory(ids["inference"])
    report = resolve_artifacts(profile, dag, [ids["inference"]], inventory=pins, artifact_root=tmp_path)
    model_check = next(item for item in report.checks if item.input_path == "model.pt")
    assert model_check.status == status
    assert not report.skipped_stages
    assert len(report.remaining_dag.dependencies) == 2


def test_manifest_must_match_commit_stage_and_input(tmp_path, pipeline):
    profile, dag, ids = pipeline
    for pins, error in [
        (inventory(ids["inference"], commit="2" * 40), "repository and commit"),
        (inventory(ids["inference"], input_path="other.pt"), "Invalid artifact pin"),
        (inventory(ids["training"]), "Invalid artifact pin"),
    ]:
        with pytest.raises(ValueError, match=error):
            resolve_artifacts(profile, dag, inventory=pins, artifact_root=tmp_path)


def test_discovery_preserves_sources_and_availability_unknown(pipeline):
    profile, dag, _ = pipeline
    report = resolve_artifacts(profile, dag)
    links = {item.source_url: item for item in report.candidates if item.source_url}
    release = links["https://github.com/example/pipeline/releases/download/v1/model.pt"]
    assert release.version == "v1"
    assert release.kind == "weights"
    assert release.evidence.commit == COMMIT
    data = links["https://huggingface.co/datasets/example/data"]
    assert data.availability == data.download_permission == "unknown"
    assert {item.description for item in report.candidates if item.kind == "cache"} >= {"data/features.bin"}
    assert report.remaining_dag == dag


def test_cli_accepts_saved_reports_and_manifest(tmp_path, pipeline):
    profile, dag, ids = pipeline
    profile_path = tmp_path / "repo.json"
    profile_path.write_text(profile.model_dump_json(), encoding="utf-8")
    dag_path = tmp_path / "stage.json"
    dag_path.write_text(dag.model_dump_json(), encoding="utf-8")
    inventory_path = tmp_path / "inventory.json"
    inventory_path.write_text(inventory(ids["inference"]).model_dump_json(), encoding="utf-8")
    (tmp_path / "model.pt").write_bytes(MODEL)
    result = subprocess.run(
        [sys.executable, "-m", "repopilot.artifact_resolver", str(profile_path),
         "--dag", str(dag_path), "--target", ids["inference"],
         "--inventory", str(inventory_path), "--artifact-root", str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, check=True,
    )
    report = ArtifactResolution.model_validate_json(result.stdout)
    assert report.skipped_stages == [ids["data_preparation"], ids["training"]]
