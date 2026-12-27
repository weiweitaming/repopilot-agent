import pytest
from test_entry_agent import scan
from test_evidence_planner import ID
from repopilot.stage_analyzer import analyze_stages
from repopilot.artifact_resolver import resolve_artifacts
from repopilot.environment_models import EnvironmentProfile
from repopilot.feasibility_engine import evaluate_feasibility

CODE = """import json
import torch
cfg = json.load(open('settings/infer.json', 'r'))
torch.load(cfg['weights'])
model.to(cfg['device'])
"""
DATA = """{
  "weights": "models/demo.pt",
  "device": "cuda",
  "unused": "not-for-model"
}"""


def run(chooser, code=CODE, data=DATA):
    return scan(chooser, {"README.md":"python infer.py", "infer.py":code,
                          "settings/infer.json":data,
                          "settings/train.json":'{"weights":"wrong.pt","device":"mps"}'})


def first(ctx, allowed):
    return allowed[0]


def test_switch_after_source_failure():
    calls = []
    def choose(ctx, allowed):
        calls.append(ctx)
        assert 'not-for-model' not in str(ctx)
        return first(ctx, allowed)
    p=run(choose)
    assert [c['task'] for c in calls]==['plan_evidence','config_evidence']*2
    assert all(c['failure'] and c['files']=={'0':'settings/infer.json'} for c in calls[1::2])
    items=[f for f in p.startup[ID] if f.kind in ('input','backend')]
    assert [(f.value,f.evidence.path,f.evidence.line_start) for f in items]==[
        ('models/demo.pt','settings/infer.json',2),('cuda','settings/infer.json',3)]
    assert [[e.line_start for e in f.trace] for f in items]==[[3,4],[3,5]]
    assert sum(e.action=="改查配置" for e in p.tool_events)==2
    resolution=resolve_artifacts(p,analyze_stages(p),[ID])
    device=EnvironmentProfile(device_id='local',device_type='local',cuda=False,mps=True,pytorch=True)
    result,=evaluate_feasibility(p,resolution,[device]).devices
    checks={c.field:c for c in result.stages[0].checks}
    assert checks['cuda'].status=='unmet' and checks['models/demo.pt'].status=='unknown'
    assert result.startup_validation==result.target_validation=='not_run'


@pytest.mark.parametrize('data', ['{}','{"weights":"../bad.pt"}','{"weights":"x","weights":"y"}',
    '{"nested":{"weights":"x.pt"}}','{"weights":"https://example.com/a.pt"}','{bad json'])
def test_bad_config(data):
    assert any(f.value=='checkpoint source' for f in run(first,data=data).startup[ID])


@pytest.mark.parametrize('replacement', ["cfg['weights']='other.pt'", "cfg.update(other)", "mutate(cfg)",
    "if flag: cfg = train", "cfg = other"])
def test_modified_binding(replacement):
    p=run(first,CODE.replace("torch.load",replacement+"\ntorch.load"))
    assert any(f.value=='checkpoint source' for f in p.startup[ID])


@pytest.mark.parametrize('action',['stop','config:1','read:../secret'])
def test_bad_action(action):
    calls=[]
    def choose(ctx, allowed):
        calls.append(ctx)
        return action if ctx['task']=='config_evidence' else first(ctx,allowed)
    p=run(choose)
    assert len(calls)==2
    assert not any(f.kind in ('input','backend') for f in p.startup[ID])


def test_shared_budget():
    code=CODE.replace("model.to(cfg['device'])","torch.load(cfg['second'])\ntorch.load(cfg['third'])")
    calls=[]
    def choose(ctx,allowed):
        calls.append(ctx)
        return first(ctx,allowed)
    p=run(choose,code,'{"weights":"a.pt","second":"b.pt","third":"c.pt"}')
    assert len(calls)==4
    assert [f.value for f in p.startup[ID] if f.kind=='input']==['a.pt','b.pt']
    assert any(f.value=='checkpoint source' for f in p.startup[ID])


def test_with_open_and_source_excerpt():
    source=CODE.replace("cfg = json.load(open('settings/infer.json', 'r'))",
                        "with open('settings/infer.json', encoding='utf-8') as f:\n    cfg = json.load(f)")
    p=run(first,source,'{"unused":"not-for-model", "weights" : "weights/x.pt","device":"cuda"}')
    fact,=[f for f in p.startup[ID] if f.kind=='input']
    assert fact.evidence.text == '"weights" : "weights/x.pt"'
    assert [(e.line_start,e.line_end) for e in fact.trace]==[(3,4),(5,5)]


@pytest.mark.parametrize("source", [
    CODE.replace("open(", "other("), CODE.replace("'r'", "'w'"),
    CODE.replace("settings/infer", "../settings/infer"),
    CODE.replace("cfg =", "open = custom\ncfg ="),
    CODE.replace("torch.load(cfg['weights'])", "torch.load(cfg['weights'], map_location=other())"),
])
def test_no_uncertain_reads(source):
    assert any(f.value=='checkpoint source' for f in run(first,source).startup[ID])
