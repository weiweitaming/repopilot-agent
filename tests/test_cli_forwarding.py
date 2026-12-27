import pytest
from test_device_routes import assess

FLAG = """import argparse
import torch
def classify(net, local=False):
    target = 'cuda' if not local else 'cpu'
    net.to(target)
if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--host-only', action='store_true')
    opts = cli.parse_args()
    classify(model, local=opts.host_only)
"""
FIRE = """from fire import Fire
import torch
def generate(device='cuda' if torch.cuda.is_available() else 'cpu'):
    result = pipeline('classify', device=device)
if __name__ == '__main__':
    Fire(generate)
"""


def test_flag_default():
    _, checks = assess(FLAG)
    check, = [c for c in checks if c.field == 'cuda']
    assert check.status == 'unmet' and '--host-only' in check.detail
    assert check.bypass == 'repository_branch'
    assert {4, 5, 8, 9, 10} <= {e.line_start for e in [check.evidence, *check.trace] if e.path == 'infer.py'}
    assert not any(c.field == 'dynamic device' for c in checks)


def test_flag_selected():
    _, checks = assess(FLAG, '--host-only')
    assert any(c.selected_backend == 'cpu' and '--host-only' in c.device_evidence for c in checks)
    assert not any(c.field == 'cuda' for c in checks)


@pytest.mark.parametrize('old,new', [
    ('opts.host_only', 'other.host_only'), ('cli.parse_args()', 'cli.parse_args(argv)'),
    ('    classify(model', '    opts.host_only = override\n    classify(model'),
    ('    net.to', '    target = config\n    net.to'),
    ('    target =', '    local = override\n    target ='),
    ("action='store_true'", "action='store_true', default=True"),
    ('    opts =', '    cli.set_defaults(host_only=True)\n    opts ='),
    ('    net.to(target)', '    return target'),
])
def test_flag_unknown(old, new):
    assert not any(c.field == 'cuda' for c in assess(FLAG.replace(old, new))[1])


@pytest.mark.parametrize('cuda,expected', [(False, 'cpu'), (True, 'cuda')])
def test_fire_default(cuda, expected):
    _, checks = assess(FIRE, cuda=cuda)
    route, = [c for c in checks if c.field == 'device_route']
    assert route.selected_backend == expected
    assert {1, 3, 4, 6} <= {e.line_start for e in [route.evidence, *route.trace] if e.path == 'infer.py'}


@pytest.mark.parametrize('old,new,args', [
    ('from fire', 'from unrelated', ''), ('Fire(generate)', 'Fire(other)', ''),
    ('    result', '    device = override\n    result', ''),
    ('    Fire', '    Fire = fake\n    Fire', ''),
    ('device=device', 'device=other', ''), ('', '', '--device mps'),
])
def test_fire_unknown(old, new, args):
    assert not any(c.field == 'device_route' for c in assess(FIRE.replace(old, new), args)[1])


@pytest.mark.parametrize('decorator,known', [('torch.inference_mode()', True), ('replace()', False)])
def test_fire_decorator(decorator, known):
    code = FIRE.replace('def generate', '@' + decorator + '\ndef generate')
    assert any(c.field == 'device_route' for c in assess(code)[1]) == known


def test_retry_public_factory_without_asserting_invocation():
    from test_entry_agent import scan, analyze_stages
    contexts = []
    def choose(context, allowed):
        contexts.append(context)
        return 'read:0' if len(contexts) == 1 else 'read:1' if context.get('retry_exports') else 'stop'
    p = scan(choose, {'base.py': 'def helper(): pass',
                      'models.py': "__all__ = ['create_model']\ndef create_model(): return Model()"})
    assert contexts[1].get('retry_exports') == {'1': 'create_model'}
    assert not analyze_stages(p).stages
    assert any(e.action == '入口线索' and 'create_model' in e.detail for e in p.tool_events)
