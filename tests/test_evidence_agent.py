import pytest
from test_entry_agent import scan
from repopilot.feasibility_engine import startup_check
from repopilot.environment_models import EnvironmentProfile

SCRIPT = """import argparse
import torch
def cli():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args().__dict__
    device: str = args.pop('device')
    model = load_model(device=device)
if __name__ == '__main__':
    cli()
"""


def review(code=SCRIPT, chooser=None, suffix=""):
    files = {"infer.py": code, "README.md": "python infer.py" + suffix}
    return scan(chooser, files).startup["command:README.md:1"]


def inspect(context, allowed):
    assert context["task"] == "device_evidence"
    return next(a for a in allowed if a.startswith("inspect:"))


def unknown(facts):
    return any(f.value == "dynamic device" for f in facts)


def test_whisper_default_chain():
    assert unknown(review())
    calls = []
    def choose(context, allowed):
        calls.append(context["focus"])
        return inspect(context, allowed)
    facts = review(chooser=choose)
    assert not unknown(facts)
    route, = [f for f in facts if f.kind == "automatic_route"]
    assert calls == ["device", "args", "parser"]
    assert route.evidence.line_start == 5
    assert [e.line_start for e in route.trace] == [6, 7, 8]
    for cuda, expected in [(False, "cpu"), (True, "cuda"), (None, None)]:
        device = EnvironmentProfile(device_type="local", device_id="mac", cuda=cuda, mps=True)
        assert startup_check(route, device).selected_backend == expected


@pytest.mark.parametrize("before,after", [
    ("args.pop('device')", "args.pop('other')"),
    ("args.pop('device')", "args.pop('device')\n    if flag: device = 'cuda'"),
    ("args = parser", "parser.set_defaults(device='cuda')\n    args = parser"),
    ("device: str", "args['device'] = 'cuda'\n    device: str"),
    ("parser.parse_args()", "other.parse_args()"),
    ("default=", "type=force_cuda, default="),
])
def test_cannot_invent_chain(before, after):
    assert unknown(review(SCRIPT.replace(before, after), inspect))


def test_override_and_invalid_actions():
    assert unknown(review(chooser=inspect, suffix=" --device cuda"))
    for action in ("stop", "inspect:../secret", "select:0"):
        assert unknown(review(chooser=lambda *_: action))


def test_wrong_inspected_binding_is_rejected():
    script = SCRIPT.replace("    device: str", "    lang = args.pop('lang')\n    device: str")
    # Repeat the original ID, not the first remaining (now correct) option.
    assert unknown(review(script, lambda *_: "inspect:0"))
    assert not unknown(review(script, inspect))
    def select(context, allowed):
        if context["focus"] == "device":
            assert len(context["files"]) == 2
            return "inspect:1"
        return inspect(context, allowed)
    assert not unknown(review(script, select))


def test_review_is_bounded_across_calls():
    calls = []
    def choose(context, allowed):
        calls.append(context["focus"])
        return inspect(context, allowed)
    facts = review(SCRIPT.replace("    model =", "    load_model(device=device)\n    model ="), choose)
    assert len(calls) == 4
    assert unknown(facts)
    assert sum(f.kind == "automatic_route" for f in facts) == 1
