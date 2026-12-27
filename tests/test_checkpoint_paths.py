from hashlib import sha256

import pytest

from repopilot.artifact_models import ArtifactInventory, ArtifactPin
from repopilot.artifact_resolver import resolve_artifacts
from repopilot.environment_models import EnvironmentProfile
from repopilot.feasibility_engine import evaluate_feasibility
from repopilot.stage_analyzer import analyze_stages
from test_static_path import snapshot


def plan(directory="checkpoints", leaf='"best_model.pt"', extra=False):
    output = " --save-path labels.json" if extra else ""
    other = " --input-file labels.json" if extra else ""
    profile = snapshot({
        "README.md": (f"python scripts/train.py --save-dir {directory}{output}\n"
                      f"python evaluate.py --checkpoint checkpoints/best_model.pt{other}\n").encode(),
        "scripts/train.py": b"from demo.train import main\nif __name__ == '__main__': main()\n",
        "src/demo/train.py": ('import os, torch\ndef main():\n    args = parse_args()\n'
                              '    for epoch in range(5):\n        if improved:\n'
                              f'            path = os.path.join(args.save_dir, {leaf})\n'
                              '            torch.save(model, path)\n').encode(),
        "evaluate.py": b"import torch\ntorch.load(args.checkpoint)\n",
        "train.py": b"",
    })
    return profile, analyze_stages(profile)


def test_checkpoint_dependency_evidence():
    profile, dag = plan()
    edge, = dag.dependencies
    assert edge.artifact == "checkpoints/best_model.pt"
    assert (edge.output_evidence.line_start, edge.input_evidence.line_start) == (1, 2)
    assert edge.save_evidence.path == "src/demo/train.py"
    assert (edge.save_evidence.line_start, edge.save_evidence.line_end) == (6, 7)
    assert edge.save_evidence.commit == profile.commit


@pytest.mark.parametrize("extra", [False, True])
def test_skip_only_if_all_needed_inputs_verified(tmp_path, extra):
    profile, dag = plan(extra=extra)
    target = "command:README.md:2"
    path = "checkpoints/best_model.pt"
    assert len(resolve_artifacts(profile, dag, [target]).remaining_dag.stages) == 2
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / path).write_bytes(b"fixture")
    inventory = ArtifactInventory(repository_url=profile.repository_url, commit=profile.commit, pins=[
        ArtifactPin(consumer=target, input_path=path, sha256=sha256(b"fixture").hexdigest(),
                    compatibility_source="Synthetic compatibility pin for static test only")])
    result = resolve_artifacts(profile, dag, [target], inventory=inventory, artifact_root=tmp_path)
    assert result.skipped_stages == ([] if extra else ["command:README.md:1"])
    assert len(result.remaining_dag.stages) == (2 if extra else 1)


@pytest.mark.parametrize("directory,leaf", [("other", '"best_model.pt"'), ("checkpoints", "get_name()")])
def test_unconfirmed_checkpoint(directory, leaf):
    profile, dag = plan(directory, leaf)
    assert not dag.dependencies
    result = resolve_artifacts(profile, dag, ["command:README.md:2"])
    report = evaluate_feasibility(profile, result, [EnvironmentProfile(device_id="local", device_type="local")])
    item, = [c for c in report.devices[0].stages[0].checks if c.category == "artifact"]
    assert item.status == "unknown" and item.field == "checkpoints/best_model.pt"
