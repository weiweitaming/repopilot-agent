import pytest
from test_evidence_planner import run, plan, ID
from repopilot.artifact_resolver import resolve_artifacts
from repopilot.stage_analyzer import analyze_stages
from repopilot.environment_models import EnvironmentProfile
from repopilot.feasibility_engine import evaluate_feasibility

DEPTH = """import torch
import argparse
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--encoder', type=str, default='vitl', choices=['vitl','vitb'])
    args = parser.parse_args()
    model.load_state_dict(torch.load(f'checkpoints/model_{args.encoder}.pth', map_location='cpu'))
"""
LDM = """import torch
def build(config, ckpt, verbose=False):
    print(ckpt)
    data = torch.load(ckpt, map_location='cpu')
if __name__ == '__main__':
    model = build(config, 'models/demo.ckpt')
"""


@pytest.mark.parametrize('source,path,line,trace', [
    (DEPTH, 'checkpoints/model_vitl.pth', 5, [6,7]),
    (LDM, 'models/demo.ckpt', 6, [2,4]),
    (LDM.replace("config, 'models", "config, ckpt='models"), 'models/demo.ckpt', 6, [2,4]),
])
def test_paths(source, path, line, trace):
    p = run(plan, source)
    item, = next(s for s in analyze_stages(p).stages if s.stage_id == ID).inputs
    assert item.path == path
    resolution = resolve_artifacts(p, analyze_stages(p), [ID])
    device = EnvironmentProfile(device_type="local", device_id="mac", pytorch=True)
    result, = evaluate_feasibility(p, resolution, [device]).devices
    check, = [c for c in result.stages[0].checks if c.evidence and c.evidence.line_start == line]
    assert check.status == 'unknown'
    assert [e.line_start for e in check.trace] == trace
    assert result.startup_validation == result.target_validation == 'not_run'


@pytest.mark.parametrize('source', [
    DEPTH.replace('type=str', 'type=change'),
    DEPTH.replace("default='vitl'", "default=dynamic()"),
    DEPTH.replace('    model.', '    args.encoder = other\n    model.'),
    DEPTH.replace('    model.', "    parser.set_defaults(encoder='vitb')\n    model."),
    DEPTH.replace('args.encoder}', 'args.encoder.lower()}'),
    DEPTH.replace('checkpoints/', '../'),
    LDM + "    build(config, 'other.ckpt')\n",
    LDM.replace('print(ckpt)', 'ckpt = change(ckpt)'),
    LDM.replace("'models/demo.ckpt'", 'unknown'),
    LDM.replace('def build', '@decorator\ndef build'),
])
def test_ambiguous_paths_stay_unknown(source):
    facts = run(plan, source).startup[ID]
    assert any(f.value == "checkpoint source" for f in facts)
    assert not any(f.kind == "input" for f in facts)


def test_explicit_encoder_does_not_inherit_default():
    from test_entry_agent import scan
    p = scan(plan, {"README.md": "python infer.py --encoder vitb", "infer.py": DEPTH})
    assert any(f.value == 'checkpoint source' for f in p.startup[ID])
    assert not any(f.kind == 'input' for f in p.startup[ID])
