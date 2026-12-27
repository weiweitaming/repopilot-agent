import pytest
from test_entry_agent import scan

CLICK = """import click
import torch
presets = {'tiny': dict(size=8)}
def render(size, device=torch.device('cuda')):
    model.to(device)
@click.command()
@click.option('--preset', type=str)
@click.option('--size', type=int)
def launch(preset, **params):
    if preset is not None:
        for k, v in presets[preset].items():
            if params[k] is None:
                params[k] = v
    render(**params)
if __name__ == '__main__':
    launch()
"""
ENTRY = """import service as api
def dispatch(fun):
    fun()
def main():
    mode = options.mode
    if mode == 'train':
        dispatch(fun=api.train)
    elif mode == 'test':
        dispatch(fun=api.evaluate)
if __name__ == '__main__':
    main()
"""
CHILD = """import torch
def build():
    index = torch.cuda.current_device()
    model.cuda(device=index)
def evaluate():
    build()
def train():
    pass
"""


def first(ctx, allowed):
    return allowed[0]


def assess(code, child='', args='', choose=first):
    goal = 'evaluation' if child else 'inference'
    name = 'evaluate.py' if child else 'infer.py'
    p=scan(choose, {'README.md':'python '+name+args, name:code, 'service.py':child}, goal=goal)
    return p, p.startup['command:README.md:1']


def test_unpack_proven():
    _, facts=assess(CLICK)
    f, = [f for f in facts if f.kind=='backend']
    assert f.value=='cuda' and f.evidence.line_start==4
    assert {3,5,11,14,16} <= {e.line_start for e in f.trace}


@pytest.mark.parametrize('code', [
    CLICK.replace('dict(size=8)',"dict(size=8, device='cpu')"),
    CLICK.replace('dict(size=8)',"get_config()"),
    CLICK.replace("'--size'", "'--device'"),
    CLICK.replace("'--size'", "'--size', 'device'"),
    CLICK.replace('    render(**params)', "    params['device'] = 'cpu'\n    render(**params)"),
    CLICK.replace('    render(**params)', "    alter(params)\n    render(**params)"),
    CLICK.replace('    render(**params)', "    params.update(other)\n    render(**params)"),
    CLICK.replace('    render(**params)', "    return\n    render(**params)"),
    CLICK.replace('    model.to', "    device = other\n    model.to"),
    CLICK.replace('    model.to', "    if train: model.to"),
    CLICK.replace('    launch()', "    other()"),
    CLICK.replace('    render(**params)', "    render(**params, **other)"),
    CLICK.replace('def render', '@wrapper\ndef render'),
    CLICK.replace('def render', "presets['tiny'] = other\ndef render"),
])
def test_unknown_keys_do_not_prove_default(code):
    assert not any(f.kind=='backend' for f in assess(code)[1])


def test_callback_is_conditional_without_known_mode_and_dispatcher():
    p, facts = assess(ENTRY.replace('dispatch(fun=api.evaluate)', 'external.run(fun=api.evaluate)'), CHILD)
    f, = [f for f in facts if f.value=='conditional CUDA callback']
    assert f.kind=='unresolved' and f.evidence.path=='service.py'
    assert {('evaluate.py',9),('service.py',6)} <= {(t.path,t.line_start) for t in f.trace}
    assert not any(f.kind=='backend' for f in facts)


@pytest.mark.parametrize('child', [CHILD.replace('    build()', '    pass'),
    CHILD.replace('    build()', '    if train: build()'),
    CHILD.replace('    index =', '    if train: index =').replace('    model.cuda', '    if train: model.cuda'),
    CHILD.replace('def evaluate', '@wrapper\ndef evaluate')])
def test_unreachable_callback(child):
    assert not any(f.value=='conditional CUDA callback' for f in assess(ENTRY,child)[1])


@pytest.mark.parametrize('choose',[None,lambda *_:'stop',lambda *_:'trace:999'])
def test_controlled_investigation(choose):
    assert not any(f.kind=='backend' for f in assess(CLICK,choose=choose)[1])
    assert not any(f.value=='conditional CUDA callback' for f in assess(ENTRY,CHILD,choose=choose)[1])


@pytest.mark.parametrize('body,expected', [
    ('    class Rows:\n        def __iter__(self):\n            yield 1', True),
    ('    yield 1', False),
    ('    def inner():\n        yield 1', True),
    ('    if skip: return', False),
])
def test_generator_scope(body,expected):
    code = CLICK.replace('    model.to', body + '\n    model.to')
    assert any(f.kind=='backend' for f in assess(code)[1]) == expected


TYPED = CLICK.replace("dict(size=8)", "dict(size='base')").replace(
    "'--size', type=int", "'--size', type=str").replace(
    '    model.to(device)', '    if isinstance(size, str):\n        model.to(device)').replace(
    '    render(**params)', '    if params.size is None:\n        raise ValueError()\n    render(**params)').replace(
    '    if preset', '    params = dnnlib.EasyDict(params)\n    if preset').replace(
    'import click', 'import click\nimport dnnlib')


@pytest.mark.parametrize('old,new,expected', [
    ('', '', True), ("size='base'", 'size=42', False),
    ('    if isinstance', '    size = other\n    if isinstance', False),
    ('    if params.size', "    params.device = 'cpu'\n    if params.size", False),
    ('    if params.size', '    params.size = other\n    if params.size', False),
    ('    if params.size', '    if alternate', False),
    ('    if params.size', '    params.update(extra)\n    if params.size', False),
])
def test_typed_branch_requires_proven_string(old,new,expected):
    assert any(f.kind=='backend' for f in assess(TYPED.replace(old,new))[1]) == expected


def test_current_device_is_still_a_cuda_use():
    _, facts = assess(ENTRY, CHILD.replace('    model.cuda','    if train: model.cuda'))
    assert any(f.value=='conditional CUDA callback' for f in facts)
