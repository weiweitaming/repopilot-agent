import pytest
from test_review_paths import TRAIN
from test_entry_agent import scan, analyze_stages
from repopilot.artifact_resolver import resolve_artifacts
from repopilot.feasibility_engine import evaluate_feasibility
from repopilot.environment_models import EnvironmentProfile


def cuda_blocked(source):
    p = scan(files={"train.py": source, "README.md": "python train.py"}, goal="training")
    resolution = resolve_artifacts(p, analyze_stages(p), ["command:README.md:1"])
    device = EnvironmentProfile(device_id="mac", device_type="local", cuda=False, mps=True, pytorch=True)
    result = evaluate_feasibility(p, resolution, [device]).devices[0]
    assert result.startup_validation == result.target_validation == "not_run"
    return any(c.field == "cuda" and c.status == "unmet" for s in result.stages for c in s.checks)


@pytest.mark.parametrize("before", ["return", "if skip: return", "raise RuntimeError()", "train_loader = []",
                                     "train_loader = ()", "train_loader = range(0)", "empty = []\n    train_loader = empty"])
def test_unreachable_batch(before):
    assert not cuda_blocked(TRAIN.replace("    for epoch", f"    {before}\n    for epoch"))


@pytest.mark.parametrize("value,expected", [("0", False), ("-2", False), ("count", False),
                                             ("2", True), ("1, **settings", False)])
def test_parser_override(value, expected):
    source = TRAIN.replace("    opt = parser", f"    parser.set_defaults(epochs={value})\n    opt = parser")
    assert cuda_blocked(source) == expected


@pytest.mark.parametrize("source", [
    TRAIN.replace("range(1, opt.epochs + 1)", "range(opt.epochs)"),
    TRAIN.replace("epochs", "rounds"),
    TRAIN.replace("i, (images, labels) in enumerate(loader)", "images, labels in loader"),
    TRAIN.replace("    for epoch", "    train_loader = [(images, labels)]\n    for epoch"),
])
def test_equivalent_training(source):
    assert cuda_blocked(source)


def test_cuda_before_empty_loop_still_blocks():
    assert cuda_blocked(TRAIN.replace("    for epoch", "    model.cuda()\n    train_loader = []\n    for epoch"))
