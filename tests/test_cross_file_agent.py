import pytest
from test_entry_agent import scan
from repopilot.environment_models import EnvironmentProfile
from repopilot.feasibility_engine import startup_check

ENTRY = """from train import train_device
from runtime import choose as pick
def main():
    device = pick()
    model.to(device)
if __name__ == '__main__':
    main()
"""
RUNTIME = """from backends import preferred
def train_device():
    return 'cuda'
def choose():
    return preferred()
"""
BACKENDS = """import torch
def preferred():
    return 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
"""


def review(choose=None, entry=ENTRY, runtime=RUNTIME, backend=BACKENDS):
    files = {"README.md": "python infer.py", "infer.py": entry, "runtime.py": runtime,
             "train.py": "def train_device():\n    model.cuda()", "backends.py": backend}
    return scan(choose, files).startup["command:README.md:1"]


def select(ctx, allowed):
    return "inspect:" + next(i for i, line in ctx["files"].items() if ctx["focus"] in line)


def unknown(facts):
    return any(f.value == 'dynamic device' for f in facts)


def test_follow_import_alias_and_forwarding():
    assert unknown(review())
    actions = []
    def choose(ctx, allowed):
        actions.append(ctx['focus'])
        return select(ctx, allowed)
    facts = review(choose)
    assert not unknown(facts)
    assert actions == ['pick', 'choose', 'preferred', 'preferred']
    fact, = [f for f in facts if f.kind == 'automatic_route']
    assert (fact.evidence.path, fact.evidence.line_start) == ('backends.py', 3)
    assert [(e.path, e.line_start) for e in fact.trace] == [
        ('infer.py', 2), ('runtime.py', 1), ('runtime.py', 5), ('infer.py', 4), ('infer.py', 5)]
    assert not any(f.kind == 'backend' for f in facts)
    device = EnvironmentProfile(device_id='mac', device_type='local', cuda=False, mps=True)
    assert startup_check(fact, device).selected_backend == 'mps'


def test_direct_forced_cuda():
    facts = review(select, entry=ENTRY.replace("device = pick()\n    model.to(device)", "load(device=pick())"),
                   runtime="def choose():\n    return 'cuda'")
    fact, = [f for f in facts if f.kind == 'backend']
    assert fact.value == 'cuda' and fact.evidence.path == 'runtime.py'
    assert fact.trace[-1].line_start == 4


@pytest.mark.parametrize('options', [
    {'entry': ENTRY.replace('main():', 'main(pick):')},
    {'entry': ENTRY.replace('device =', 'pick = other\n    device =')},
    {'entry': ENTRY.replace('model.to', 'if flag: device = other()\n    model.to')},
    {'runtime': 'def choose():\n    if flag: return "cuda"\n    return "cpu"'},
    {'runtime': 'def choose(): return "cuda"\nchoose = other'},
    {'runtime': '@custom\ndef choose(): return "cuda"'},
    {'runtime': 'from missing import other\ndef choose(): return other()'},
    {'backend': 'from runtime import choose\ndef preferred(): return choose()'},
])
def test_ambiguous_or_incomplete(options):
    assert unknown(review(select, **options))


@pytest.mark.parametrize('action', ['inspect:0', 'inspect:../secret', 'stop'])
def test_reject_wrong_file(action):
    assert unknown(review(lambda *_: action))


def test_device_specific_final_report():
    from repopilot.artifact_resolver import resolve_artifacts
    from repopilot.feasibility_engine import evaluate_feasibility
    from repopilot.stage_analyzer import analyze_stages

    profile = scan(select, {"README.md": "python infer.py", "infer.py": ENTRY,
                            "runtime.py": RUNTIME, "backends.py": BACKENDS,
                            "train.py": "def train_device():\n    model.cuda()"})
    plan = resolve_artifacts(profile, analyze_stages(profile), ["command:README.md:1"])
    devices = [EnvironmentProfile(device_type="local", device_id="mac", pytorch=True,
                                  cuda=False, mps=True),
               EnvironmentProfile(device_type="remote", device_id="gpu", pytorch=True,
                                  cuda=True, mps=False)]
    report = evaluate_feasibility(profile, plan, devices)
    assert len(report.devices) == 2
    for device in report.devices:
        check, = [c for s in device.stages for c in s.checks if c.field == "device_route"]
        assert check.selected_backend == {"mac": "mps", "gpu": "cuda"}[device.device_id]
        assert check.evidence.path == "backends.py"
        assert check.trace[-1].path == "infer.py"
        assert all(e.commit == profile.commit for e in [check.evidence, *check.trace])
        assert device.startup_validation == device.target_validation == "not_run"
