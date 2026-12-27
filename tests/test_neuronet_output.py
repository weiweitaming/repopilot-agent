from hashlib import sha256

import pytest

from repopilot.artifact_models import ArtifactInventory
from repopilot.artifact_resolver import resolve_artifacts
from repopilot.environment_models import EnvironmentProfile
from repopilot.feasibility_engine import evaluate_feasibility
from repopilot.models import RepositoryProfile
from repopilot.extract import Extractor
from repopilot.stage_analyzer import analyze_stages


def sample_inputs(root):
    profile = RepositoryProfile(repository_url="https://github.com/Usman548/NeuroNet-AD",
                                requested_ref="fixture", commit="a" * 40)
    Extractor(profile, "README.md", """python scripts/preprocess.py --input-dir raw --output-dir Output
python scripts/train.py --data-dir Output --save-path checkpoints/best_model.pt
python scripts/evaluate.py --data-dir Output --checkpoint checkpoints/best_model.pt
""").scan("readme")
    dag = analyze_stages(profile)
    target = dag.stages[-1].stage_id
    files = {}
    for label in ("B", "A"):
        for view in ("axial", "coronal", "sagittal"):
            for name in ("1.png", "2.png"):
                path = f"{label}/{view}/{name}"
                file = root / "Output" / path
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(path.encode())
                files[path] = sha256(path.encode()).hexdigest()
    weight = "checkpoints/best_model.pt"
    (root / "checkpoints").mkdir()
    (root / weight).write_bytes(b"synthetic")
    digest = sha256(b"synthetic").hexdigest()
    evidence = dict(consumer=target, files=files, class_to_idx={"A": 0, "B": 1},
                    mapping_source="synthetic training labels", checkpoint_sha256=digest,
                    compatibility_source="synthetic review of data, labels and checkpoint")
    return profile, dag, target, weight, digest, evidence


def sample(root):
    profile, dag, target, weight, digest, evidence = sample_inputs(root)

    def run():
        inventory = ArtifactInventory(repository_url=profile.repository_url, commit=profile.commit,
            pins=[dict(consumer=target, input_path=weight, sha256=digest, compatibility_source="fixture")],
            neuronet_output=evidence)
        result = resolve_artifacts(profile, dag, [target], inventory=inventory, artifact_root=root)
        report = evaluate_feasibility(profile, result, [EnvironmentProfile(device_id="local",device_type="local")],
                                      artifact_device="local")
        return result, report
    return evidence, run


def test_complete_output(tmp_path):
    _, run = sample(tmp_path)
    result, report = run()
    assert [s.kind for s in result.remaining_dag.stages] == ["evaluation"]
    assert report.neuronet_output.reusable
    assert any(c.field == "Output" and c.status == "met" for c in report.devices[0].stages[0].checks)


@pytest.mark.parametrize("view", ["axial", "coronal", "sagittal"])
def test_equal_counts_wrong_names(tmp_path, view):
    _, run = sample(tmp_path)
    old = tmp_path / "Output" / "B" / view / "1.png"
    old.rename(old.with_name("other.png"))
    result, report = run()
    assert not report.neuronet_output.structure_ok
    assert f"B/{view}/1.png" in report.neuronet_output.missing
    assert result.skipped_stages == ["command:README.md:2"]


@pytest.mark.parametrize("change", [
    {"class_to_idx": None}, {"mapping_source": ""}, {"class_to_idx": {"A": 1, "B": 0}},
    {"mapping_source": "unknown"}, {"files": {}}, {"checkpoint_sha256": "0" * 64}, {"compatibility_source": ""},
])
def test_structure_alone_never_skips(tmp_path, change):
    evidence, run = sample(tmp_path)
    evidence.update(change)
    result, report = run()
    assert report.neuronet_output.structure_ok and not report.neuronet_output.reusable
    assert result.skipped_stages == ["command:README.md:2"]


def test_changed_bytes_and_symlink(tmp_path):
    _, run = sample(tmp_path)
    path = tmp_path / "Output/A/axial/1.png"
    path.write_bytes(b"changed")
    assert not run()[1].neuronet_output.manifest_ok
    path.unlink()
    path.symlink_to("2.png")
    assert not run()[1].neuronet_output.structure_ok


def test_wrong_local_checkpoint_keeps_both_producers(tmp_path):
    _, run = sample(tmp_path)
    (tmp_path / "checkpoints/best_model.pt").write_bytes(b"other")
    result, report = run()
    assert not report.neuronet_output.checkpoint_ok
    assert result.skipped_stages == []


def test_local_artifacts_never_prune_remote_report(tmp_path):
    from fastapi.testclient import TestClient
    from repopilot.app import create_app
    from repopilot.environment_inspector import save_environment
    from test_repopilot_app import settled, start

    root = tmp_path / "artifacts"
    profile, dag, target, weight, digest, evidence = sample_inputs(root)
    inventory = ArtifactInventory(repository_url=profile.repository_url, commit=profile.commit,
        pins=[dict(consumer=target, input_path=weight, sha256=digest, compatibility_source="fixture")],
        neuronet_output=evidence)
    save_environment(EnvironmentProfile(device_id="server", device_type="remote"), tmp_path / "profiles")
    app = create_app(tmp_path / "tasks.db", tmp_path / "profiles", artifact_root=root,
                     repository_reader=lambda *_: profile,
                     local_probe=lambda: EnvironmentProfile(device_id="local", device_type="local"))
    with TestClient(app, base_url="http://localhost") as client:
        task = start(client, repository_url=profile.repository_url, ref=profile.commit, goal="evaluation",
                     inspect_local=True, device_ids=["local", "server"], artifact_inventory=inventory.model_dump())
        state = settled(client, task)
        if state["status"] == "waiting_input":
            prompt, = state["interrupts"]
            assert prompt["kind"] == "missing_information"
            assert client.post(f"/api/tasks/{task}/resume", json={
                "action": "finish", "interrupt_id": prompt["id"]}).status_code == 202
            state = settled(client, task)
        assert state["status"] == "completed", state["error"]
        report = client.get(f"/api/tasks/{task}/report").json()
    devices = {d["device_id"]: d for d in report["devices"]}
    local, remote = devices["local"], devices["server"]
    ids = [s.stage_id for s in dag.stages]
    assert [s["stage_id"] for s in remote["stages"]] == ids
    assert [s["stage_id"] for s in local["stages"]] == [target]
    assert local["skipped_stages"] == ids[:2] and remote["skipped_stages"] == []
    assert local["neuronet_output"]["reusable"] and remote["neuronet_output"] is None
    assert {c["field"] for c in local["stages"][0]["checks"]
            if c["bypass"] == "verified_input"} == {"Output", weight}
    assert all(c["artifact_evidence"] is None and c["bypass"] != "verified_input"
               for s in remote["stages"] for c in s["checks"])
    for device in (remote, local):
        assert device["retained_stages"] == [s["stage_id"] for s in device["stages"]]
