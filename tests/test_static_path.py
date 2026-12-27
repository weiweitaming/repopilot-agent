"""Offline acceptance. No Git server, model execution, or real GPU is needed."""
from hashlib import sha1
import json
from pathlib import Path

import pytest

from repopilot.artifact_models import ArtifactInventory, ArtifactPin
from repopilot.artifact_resolver import resolve_artifacts
from repopilot.environment_models import EnvironmentProfile, SoftwareVersion
from repopilot.extract import Extractor
from repopilot.feasibility_engine import evaluate_feasibility
from repopilot.feasibility_models import RequirementsManifest, ReviewedStage
from repopilot.models import RepositoryProfile, SourceFile
from repopilot.repo_analyzer import scan_snapshot
from repopilot.stage_analyzer import analyze_stages

ROOT = Path(__file__).parent / "fixtures/static_path"
URL = "https://example.invalid/offline/static_path"
COMMIT = "e55b1e4665857042bc9e18bfab2f2d92dde4aabf"
WEIGHT = "a4f5b3988f5f3548adbf5a24b75144daa31f6fd890654a24efc7d3a9093fa3f2"
SAMPLE = "04b8216b6d5e80d4b0f573ee75cc6de2614623c44cb5eba7a5106cf6abd07f14"


def git_object(kind, content):
    return sha1(f"{kind} {len(content)}\0".encode() + content).digest()


def snapshot(changes=None):
    files = {p.name: p.read_bytes() for p in sorted((ROOT / "source").iterdir())}
    if changes:
        files.update(changes)
    blobs = {path: git_object("blob", data) for path, data in sorted(files.items())}
    tree = git_object("tree", b"".join(b"100644 " + path.encode() + b"\0" + blob
                                       for path, blob in blobs.items()))
    identity = "RepoPilot <fixture@example.invalid> 1700000000 +0000"
    commit = git_object("commit", f"tree {tree.hex()}\nauthor {identity}\ncommitter {identity}\n\nFixture\n".encode()).hex()
    if not changes:
        assert commit == COMMIT
    profile = RepositoryProfile(repository_url=URL, commit=commit, requested_ref=commit)
    sources = [SourceFile(path=name, blob=blobs[name].hex(), size=len(content)) for name, content in files.items()]
    return scan_snapshot(profile, sources, lambda src: files[src.path].decode())


def assess(line=6, cuda=True, pinned=True, changes=None, modules=None, reviewed=True):
    profile = snapshot(changes)
    dag = analyze_stages(profile)
    target = next(s for s in dag.stages if s.stage_id == f"command:README.md:{line}")
    pins = [ArtifactPin(consumer=target.stage_id, input_path=item.path,
                        sha256=SAMPLE if item.path == "sample.txt" else WEIGHT,
                        compatibility_source="Offline fixture placeholder")
            for item in target.inputs if pinned or item.path == "sample.txt"]
    inventory = ArtifactInventory(repository_url=URL, commit=profile.commit, pins=pins)
    resolution = resolve_artifacts(profile, dag, [target.stage_id], inventory=inventory,
                                   artifact_root=ROOT / "inputs")
    # Manually reviewed scope only. No dependency or verdict is supplied here.
    manifest = RequirementsManifest(repository_url=URL, commit=profile.commit, stages=[
        ReviewedStage(stage_id=target.stage_id, coverage_evidence=Extractor(
            profile, "README.md", (ROOT / "source/README.md").read_text()).evidence(4))
    ]) if reviewed else None
    device = EnvironmentProfile(
        device_id="fixture", device_type="local", pytorch=True, cuda=cuda, mps=cuda is False,
        modules={"training_only": False, **(modules or {})},
        software={"python": SoftwareVersion(status="detected", version="3.12.2"),
                  "pytorch": SoftwareVersion(status="detected", version="2.5.0")})
    return evaluate_feasibility(profile, resolution, [device], artifact_device="fixture",
                                requirements_manifest=manifest)


BLOCKED = "当前设备或资源下这条路径阻塞"
CASES = [
    ("cuda", {}, "可进入验证"),
    ("mps", {"cuda": False}, BLOCKED),
    ("unknown_weight", {"pinned": False}, "待确认"),
    ("training_pruned", {"line": 7, "cuda": False}, "可进入验证"),
]


@pytest.mark.parametrize("name,options,expected", CASES, ids=[case[0] for case in CASES])
def test_offline(name, options, expected):
    report = assess(**options)
    device = report.devices[0]
    assert device.static_verdict == expected
    assert device.startup_validation == device.target_validation == report.artifact_load_validation == "not_run"
    assert len(device.stages) == 1
    checks = {c.field: c for c in device.stages[0].checks}
    assert checks["sample.txt"].status == checks["torch"].status == "met"
    assert checks["python"].status == checks["pytorch"].status == "met"
    assert "training_only" not in checks
    if name == "training_pruned":
        assert report.skipped_stages == ["command:README.md:2"]
        assert "cuda" not in checks
        assert checks["trained.pt"].bypass == "verified_input"
    else:
        assert checks["cuda"].status == ("unmet" if name == "mps" else "met")
        assert (checks["cuda"].evidence.path, checks["cuda"].evidence.line_start) == ("runner.py", 10)
        assert checks["model.pt"].status == ("unknown" if name == "unknown_weight" else "met")
    print(name, expected, [(c.field, c.evidence.path, c.evidence.line_start)
                           for c in checks.values() if c.status != "met"])


def test_unconditional_import_beats_unknown_weight_and_coverage():
    report = assess(pinned=False, reviewed=False, changes={"runner.py": b"import training_only\ndef run(): pass\n"})
    device = report.devices[0]
    assert device.static_verdict == BLOCKED
    missing = next(c for c in device.stages[0].checks if c.field == "training_only")
    assert missing.status == "unmet" and missing.evidence.line_start == 1


def test_only_selected_configuration_matters():
    report = assess(cuda=False, changes={"README.md": (ROOT / "source/README.md").read_bytes().replace(
        b"--device cuda", b"--config configs/selected.json"),
        "predict.py": b'import torch, argparse, json\np = argparse.ArgumentParser()\np.add_argument("--config")\n'
                      b'config = json.load(open(p.parse_known_args()[0].config))\ntorch.zeros(1, device=config["device"])\n',
        "configs/selected.json": b'{"device": "cuda"}\n', "configs/unused.yaml": b"device: mps\n"}, line=8)
    assert report.devices[0].static_verdict == BLOCKED
    assert [c.evidence.path for c in report.devices[0].stages[0].checks if c.status == "unmet"] == [
        "configs/selected.json"]


def test_unknown_backend_is_not_negative():
    assert assess(cuda=None).devices[0].static_verdict == "待确认"
    report = assess(line=8, cuda=False)
    assert report.devices[0].static_verdict == BLOCKED
    assert assess(changes={"infer.py": b"import unreported_module\n"}).devices[0].static_verdict == "待确认"


def test_backend_descriptor_only_and_active_transfer():
    stub = b'import torch\nd = torch.device("cuda")\n'
    assert assess(cuda=False, changes={"infer.py": stub}).devices[0].static_verdict == "可进入验证"
    report = assess(cuda=False, changes={"infer.py": stub + b'torch.zeros(1).to(d)\n'})
    assert report.devices[0].static_verdict == BLOCKED


def test_static_load_without_command_flag():
    profile = snapshot({"infer.py": b'import torch\ntorch.load("extra.pt")\n'})
    stage = next(s for s in analyze_stages(profile).stages if s.entrypoint == "infer.py")
    weight = next(i for i in stage.inputs if i.path == "extra.pt")
    assert weight.evidence.path == "infer.py" and weight.evidence.line_start == 2


def test_builtin_fallback_and_port_are_distinct():
    report = assess(cuda=False, changes={"infer.py": b'import torch\nif torch.cuda.is_available():\n'
                                        b'    torch.zeros(1).cuda()\nelse:\n    torch.zeros(1)\n'})
    checks = report.devices[0].stages[0].checks
    assert report.devices[0].static_verdict == "待确认"
    assert any(c.bypass == "repository_branch" for c in checks)
    assert not any(c.porting_suggestion for c in checks)
    assert any(c.porting_suggestion for c in assess(cuda=False).devices[0].stages[0].checks)


def test_imported_version_requirement_and_unused_training_dependency():
    report = assess(changes={"requirements.txt": b"training_only==1.2\ntorch>=3.0\n"})
    unmet = [c for c in report.devices[0].stages[0].checks if c.status == "unmet"]
    assert [c.field for c in unmet] == ["pytorch"]
    assert unmet[0].evidence.path == "requirements.txt" and unmet[0].evidence.line_start == 2


if __name__ == "__main__":
    print(json.dumps({name: assess(**options).model_dump(mode="json") for name, options, _ in CASES},
                     ensure_ascii=False, indent=2))
