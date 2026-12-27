import pytest
from repopilot.artifact_resolver import resolve_artifacts
from repopilot.environment_models import EnvironmentProfile
from repopilot.feasibility_engine import evaluate_feasibility
from repopilot.stage_analyzer import analyze_stages
from test_static_path import snapshot


AUTO = """import torch
d = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
model.to(d)
"""
DEFAULT = """import torch
parser.add_argument('--device', default='cuda', help='Use cuda or cpu')
args = parser.parse_args()
model.to(torch.device(args.device))
"""
EXPLICIT = """import torch
from helper import choose
parser.add_argument('--device', default='')
args = parser.parse_args()
d = choose(args.device)
model.to(d)
"""
HELPER = """import torch
def choose(device):
    cpu = device == 'cpu'
    metal = device == 'mps'
    if not cpu and not metal and torch.cuda.is_available():
        arg = 'cuda:0'
    elif metal and torch.backends.mps.is_available():
        arg = 'mps'
    else:
        arg = 'cpu'
    return torch.device(arg)
"""


def assess(source, args="", helper=HELPER, cuda=False, mps=True):
    profile = snapshot({"README.md": ("python infer.py " + args).encode(), "infer.py": source.encode(),
                        "helper.py": helper.encode(), "pyproject.toml": b""})
    device = EnvironmentProfile(device_id="mac", device_type="local", cuda=cuda, mps=mps, pytorch=True)
    result = evaluate_feasibility(profile, resolve_artifacts(profile, analyze_stages(profile),
                                  ["command:README.md:1"]), [device]).devices[0]
    return result, result.stages[0].checks


@pytest.mark.parametrize("cuda,mps,selected", [(False, True, "mps"), (True, True, "cuda"),
                                               (False, False, "cpu"), (None, True, None), (False, None, None)])
def test_auto_priority(cuda, mps, selected):
    result, checks = assess(AUTO, cuda=cuda, mps=mps)
    route, = [c for c in checks if c.field == "device_route"]
    assert route.selected_backend == selected
    assert route.route_mode == "automatic" and route.evidence.line_start == 2
    assert route.trace[-1].line_start == 3
    assert result.startup_validation == "not_run"
    assert not any(c.field == "dynamic device" for c in checks)


@pytest.mark.parametrize("args,selected", [("", "cpu"), ("--device mps", "mps"), ("--device cpu", "cpu")])
def test_explicit_mps(args, selected):
    _, checks = assess(EXPLICIT, args)
    route, = [c for c in checks if c.field == "device_route"]
    assert route.route_mode == "explicit" and route.selected_backend == selected
    assert route.evidence.path == "helper.py" and route.evidence.line_start == 7
    assert "--device mps" in route.detail


def test_default_cuda_has_documented_override():
    result, checks = assess(DEFAULT)
    check, = [c for c in checks if c.field == "cuda"]
    assert check.route_mode == "default" and check.status == "unmet"
    assert "--device cpu" in check.detail and check.porting_suggestion is None
    assert result.static_verdict.endswith("阻塞")
    assert not any(c.status == "unmet" for c in assess(DEFAULT, "--device cpu")[1])


def test_unconditional_cuda_still_blocks():
    result, checks = assess("model.cuda()\n" + AUTO)
    assert result.static_verdict.endswith("阻塞")
    assert any(c.field == "cuda" and c.status == "unmet" for c in checks)


def test_no_speculation():
    assert not any(c.field == "device_route" for c in assess(AUTO.replace("model.to(d)", "pass"))[1])
    assert not any(c.field == "device_route" for c in assess(EXPLICIT, helper=HELPER.replace(
        "metal and torch.backends.mps.is_available()", "metal or some_flag"))[1])

# Reduced from yolov9 5b1ea9a8, detect.py and utils/torch_utils.py.
FORWARDED = """from helper import choose
def run(device=''):
    device = choose(device)
    model = Model(device=device)
def parse_opt():
    parser.add_argument('--device', default='')
    return parser.parse_args()
def main(opt):
    run(**vars(opt))
if __name__ == '__main__':
    opt = parse_opt()
    main(opt)
"""
GUARDED = """import torch
def choose(device):
    device = str(device).strip().lower().replace('cuda:', '').replace('none', '')
    cpu = device == 'cpu'
    metal = device == 'mps'
    if cpu or metal:
        pass
    elif device:
        assert torch.cuda.is_available() and torch.cuda.device_count() >= len(device.replace(',', ''))
    if not cpu and not metal and torch.cuda.is_available():
        arg = 'cuda:0'
    elif metal and getattr(torch, 'has_mps', False) and torch.backends.mps.is_available():
        arg = 'mps'
    else:
        arg = 'cpu'
    return torch.device(arg)
"""


@pytest.mark.parametrize("args,cuda,expected", [
    ("--device 0", False, "blocked"), ("--device cpu", False, "cpu"),
    ("", False, "cpu"), ("", True, "cuda"), ("--device cpu", True, "cpu"),
])
def test_forwarded_selector(args, cuda, expected):
    result, checks = assess(FORWARDED, args, GUARDED, cuda=cuda)
    if expected == "blocked":
        check, = [c for c in checks if c.field == "cuda"]
        assert check.status == "unmet" and result.static_verdict.endswith("阻塞")
        assert (check.evidence.path, check.evidence.line_start) == ("helper.py", 9)
        assert {("README.md", 1), ("infer.py", 3)} <= {(e.path, e.line_start) for e in check.trace}
    else:
        route, = [c for c in checks if c.field == "device_route"]
        assert route.selected_backend == expected
        assert not any(c.field == "cuda" and c.status == "unmet" for c in checks)
    assert not any(c.field in {"device option usage", "dynamic device"} for c in checks)


@pytest.mark.parametrize("source,helper", [
    (FORWARDED.replace("**vars(opt)", "device='cpu'"), GUARDED),
    (FORWARDED, GUARDED.replace(" and torch.cuda.device_count()", " or torch.cuda.device_count()")),
    (FORWARDED, GUARDED.replace("elif device:", "elif debug:")),
    (FORWARDED, GUARDED.replace("cpu = device", "device = ''\n    cpu = device")),
])
def test_no_unproven_gpu_requirement(source, helper):
    _, checks = assess(source, "--device 0", helper)
    assert not any(c.field == "cuda" and c.status == "unmet" for c in checks)


@pytest.mark.parametrize("args", ["--device 0", "--device cpu", ""])
def test_overridden_namespace_does_not_prove_device(args):
    source = FORWARDED.replace("    run(**vars(opt))", "    opt.device = override()\n    run(**vars(opt))")
    _, checks = assess(source, args, GUARDED)
    assert not any(c.field in {"cuda", "device_route"} for c in checks)
