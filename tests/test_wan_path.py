"""Reduced static regression for Wan-Video/Wan2.1 9737cba9c1c3c4d04b33fcad41c111989865d315."""
import pytest

from repopilot.artifact_resolver import resolve_artifacts
from repopilot.environment_models import EnvironmentProfile
from repopilot.feasibility_engine import evaluate_feasibility
from repopilot.stage_analyzer import analyze_stages, parse_command
from test_static_path import snapshot


def report(task="t2v-1.3B", consume=True):
    profile = snapshot({
        "infer.py": b"", "train.py": b"", "predict.py": b"", "pyproject.toml": b"",
        "README.md": f"python generate.py --task {task} --size 832*480 --ckpt_dir ./Wan2.1-T2V-1.3B --offload_model True --t5_cpu\n".encode(),
        "generate.py": b"""import wan
def generate(args):
    if world_size > 1:
        torch.cuda.set_device(local_rank)
    if "t2v" in args.task or "t2i" in args.task:
        model = wan.WanT2V(device_id=device)
    elif "i2v" in args.task:
        cpu_only()
if __name__ == "__main__":
    generate(args)
""",
        "wan/__init__.py": b"from .text2video import WanT2V\n",
        "wan/text2video.py": b"""import torch
class WanT2V:
    def __init__(self, device_id=0):
        self.device = torch.device(f"cuda:{device_id}")
""" + (b"        self.vae = WanVAE(device=self.device)\n" if consume else b""),
    })
    stage, = analyze_stages(profile).stages
    assert stage.kind == "inference"
    device = EnvironmentProfile(device_type="local", device_id="local", pytorch=True, cuda=False, mps=True)
    return evaluate_feasibility(profile, resolve_artifacts(profile, analyze_stages(profile)), [device]).devices[0]


def test_wan_single_gpu():
    result = report()
    assert result.static_verdict == "当前设备或资源下这条路径阻塞"
    checks = result.stages[0].checks
    cuda, = [c for c in checks if c.field == "cuda" and c.status == "unmet"]
    assert (cuda.evidence.path, cuda.evidence.line_start) == ("wan/text2video.py", 4)
    assert {("generate.py", 6), ("wan/__init__.py", 1), ("wan/text2video.py", 5)} <= {
        (e.path, e.line_start) for e in cuda.trace}
    assert any(c.field == "Wan2.1-T2V-1.3B" and c.status == "unknown" for c in checks)


def test_no_cuda_from_unselected_class_or_unused_descriptor():
    for result in (report("i2v-14B"), report(consume=False)):
        assert not any(c.field == "cuda" for c in result.stages[0].checks)


@pytest.mark.parametrize("suffix", ["--size *.pt", "--size 832*480; echo hi", "--input 832*480"])
def test_keep_shell_guards(suffix):
    assert parse_command("python generate.py " + suffix) is None
