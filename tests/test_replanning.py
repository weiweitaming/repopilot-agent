import pytest
from test_entry_agent import scan, SOURCE
from test_evidence_agent import SCRIPT
from test_cross_file_agent import ENTRY, BACKENDS, RUNTIME

ID = "command:README.md:1"
POP = SCRIPT.replace("    device: str", "    lang = args.pop('lang')\n    device: str")
HELPER = "def train_device(): return 'cuda'\ndef choose(): return 'mps'"


def run(code, actions, **files):
    calls = []
    def choose(ctx, allowed):
        calls.append((ctx, allowed))
        return actions[len(calls)-1]
    profile = scan(choose, {"README.md":"python infer.py","infer.py":code,
                           "train.py":"def train_device(): return 'cuda'", **files})
    return profile, calls


def test_replan_after_unbound_pop():
    p, calls = run(POP, ["inspect:0","inspect:1","inspect:0","inspect:0"])
    assert len(calls)==4
    context, allowed = calls[1]
    assert context["failure"] and "inspect:0" not in allowed and set(context["files"])=={"1"}
    route, = [f for f in p.startup[ID] if f.kind=="automatic_route"]
    assert [e.line_start for e in route.trace]==[6,8,9]
    assert any(e.action=="重新选择证据" and e.sources[0].line_start==7 for e in p.tool_events)
    assert any(e.action=="纠错结果" and e.status=="observed" for e in p.tool_events)


@pytest.mark.parametrize("actions", [
    ["inspect:0","inspect:1","inspect:1"],
    ["inspect:1","inspect:0","inspect:1"],
])
def test_recover_import_or_function(actions):
    p, calls=run(ENTRY,actions,**{"runtime.py":HELPER})
    assert len(calls)==3
    assert [(f.kind,f.value) for f in p.startup[ID] if f.kind=="backend"]==[("backend","mps")]


@pytest.mark.parametrize("last",["stop","inspect:0","read:../secret"])
def test_wrong_choice_not_reused(last):
    p, calls=run(POP,["inspect:0",last])
    assert len(calls)==2
    assert any(f.value=="dynamic device" for f in p.startup[ID])
    assert not any(e.action=="纠错结果" and e.status=="observed" for e in p.tool_events)


def test_recovery_cannot_extend_budget():
    p,calls=run(ENTRY,["inspect:0","inspect:1","inspect:1","inspect:0"],
                **{"runtime.py":RUNTIME,"backends.py":BACKENDS})
    assert len(calls)==4
    assert any(f.value=="dynamic device" for f in p.startup[ID])
    assert any("预算" in e.detail for e in p.tool_events)


def test_entry_feedback():
    seen=[]
    def choose(ctx,allowed):
        seen.append(ctx)
        return ["read:0","read:1","select:1"][len(seen)-1]
    p=scan(choose,{"a.py":"def helper(): pass","b.py":SOURCE})
    assert seen[1]["failure"] and "read:0" not in seen[1]["allowed"]
    assert any(e.action=="改查入口" for e in p.tool_events)
