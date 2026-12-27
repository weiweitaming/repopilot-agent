import pytest
from test_entry_agent import scan
from repopilot.stage_analyzer import analyze_stages

SOURCE = """import torch
import importlib
from hardware import choose
weights = 'weights/demo.pt'
torch.load(weights)
model.to(choose())
importlib.import_module('demo_extra')
"""
ID = 'command:README.md:1'


def run(chooser, source=SOURCE, **extra):
    return scan(chooser, {"README.md": "python infer.py", "infer.py": source,
                         "hardware.py": "def choose(): return 'cuda'", **extra})


def plan(ctx, allowed):
    if ctx["task"] == "device_import":
        return "inspect:0"
    assert ctx["task"] == "plan_evidence"
    return next(a for prefix in ('dependency:', 'device:', 'checkpoint:')
                for a in allowed if a.startswith(prefix))


def test_replan_from_verified_results():
    history = []
    def choose(ctx, allowed):
        if ctx["task"] == "plan_evidence":
            history.append(ctx["observations"])
        return plan(ctx, allowed)
    p = run(choose)
    facts = p.startup[ID]
    assert [len(h) for h in history] == [0, 1, 2]
    assert history[-1][-1]["result"] == "backend"
    assert not any(f.kind == 'unresolved' for f in facts)
    assert ('module','demo_extra') in [(f.kind, f.value) for f in facts]
    item, = next(s for s in analyze_stages(p).stages if s.stage_id == ID).inputs
    assert item.path == 'weights/demo.pt'
    fact, = [f for f in facts if f.kind == 'input']
    assert (fact.evidence.line_start, fact.trace[-1].line_start) == (4, 5)


@pytest.mark.parametrize('action', ['stop','device:0','checkpoint:99','read:../secret'])
def test_invalid_plan_keeps_snapshot(action):
    assert run(lambda *_: action).startup == run(None).startup


@pytest.mark.parametrize('replacement', ["'../secret'", "get_weights()", "'a.pt'\nif flag: weights='b.pt'"])
def test_failure_does_not_block_other_tools(replacement):
    facts = run(plan, SOURCE.replace("'weights/demo.pt'", replacement)).startup[ID]
    assert any(f.value == "checkpoint source" for f in facts)
    assert any(f.kind == 'backend' for f in facts)


def test_local_module_is_not_an_external_requirement():
    facts = run(plan, **{"demo_extra.py": "raise SystemExit"}).startup[ID]
    assert any(f.value == "dynamic startup" for f in facts)
    assert not any(f.value == 'demo_extra' for f in facts)


def test_shared_plan_budget_and_no_retries():
    calls = []
    def choose(ctx, allowed):
        calls.append(allowed[0])
        return allowed[0]
    code = "import importlib\n" + "".join(
        f"importlib.import_module('extra_{i}')\n" for i in range(6))
    facts = run(choose, code).startup[ID]
    assert len(set(calls)) == len(calls) == 4
    assert sum(f.kind == "unresolved" for f in facts) == 2


def test_stop_preserves_completed_check():
    actions = iter(["checkpoint:1", "stop"])
    facts = run(lambda *_: next(actions)).startup[ID]
    assert any(f.kind == "input" for f in facts)
    assert sum(f.kind == "unresolved" for f in facts) == 2
