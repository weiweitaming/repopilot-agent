import pytest
from test_entry_agent import scan

ENTRY = """from pkg import runtime as rt
def run():
    model.to(rt.pick())
if __name__ == '__main__':
    run()
"""
HELPER = """import torch as lib
def other():
    return lib.device('cuda')
def pick():
    '''Device policy.'''
    if lib.cuda.is_available():
        return lib.device(f'cuda')
    return lib.device('cpu')
"""
CLI = """import click
import torch
@click.command()
@click.option('--name', required=True)
def render(name, place=torch.device('cuda')):
    with open(name) as f:
        model.to(place)
if __name__ == '__main__':
    render()
"""


def review(choose, code=ENTRY, helper=HELPER, args=''):
    p = scan(choose, {'README.md': 'python infer.py' + args, 'infer.py': code,
                      'pkg/runtime.py': helper})
    return p, p.startup['command:README.md:1']


def first(ctx, allowed):
    return allowed[0]


def test_replan_after_disproved_import():
    calls = []
    def choose(ctx, allowed):
        assert ctx['task'] == 'device_hypothesis'
        calls.append(ctx)
        return allowed[0]
    p, facts = review(choose)
    assert len(calls) == 2 and calls[1]['observations'][0]['reason']
    assert calls[0]['allowed'][0] not in calls[1]['allowed']
    route, = [f for f in facts if f.kind == 'automatic_route']
    assert route.value == 'cuda>cpu'
    assert (route.evidence.path, route.evidence.line_start) == ('pkg/runtime.py', 6)
    assert {('infer.py', 1), ('infer.py', 3), ('pkg/runtime.py', 8)} <= {(e.path,e.line_start) for e in route.trace}
    assert any(e.action == '排除设备假设' for e in p.tool_events)


def test_click_omitted_default():
    _, facts = review(first, CLI, args=' --name data')
    f, = [f for f in facts if f.kind == 'backend']
    assert f.value == 'cuda' and f.evidence.line_start == 5 and f.trace[-1].line_start == 7


@pytest.mark.parametrize('change', [
    CLI.replace("'--name'", "'--place'"),
    CLI.replace("'--name'", "'--name', 'place'"),
    CLI.replace('    with', '    place = override()\n    with'),
    CLI.replace('@click.command()', '@custom'),
    CLI.replace('    render()', "    render(place='cpu')"),
])
def test_no_unproven_default(change):
    assert not any(f.kind=='backend' for f in review(first, change, args=' --name data')[1])


@pytest.mark.parametrize('code,helper', [
    (ENTRY.replace('    model', '    rt = fake\n    model'), HELPER),
    (ENTRY, HELPER.replace('import torch', 'import fake')),
    (ENTRY, HELPER.replace('if lib.cuda.is_available():', 'if force:')),
    (ENTRY, HELPER.replace('def pick', '@wrapper\ndef pick')),
    (ENTRY, HELPER.replace("return lib.device('cpu')", "return fallback()")),
])
def test_ambiguous_route(code,helper):
    assert not any(f.kind in ('backend','automatic_route') for f in review(first, code, helper)[1])


@pytest.mark.parametrize('action', ['stop','verify:999','cuda','read:../private'])
def test_reject_invented_actions(action):
    p, facts = review(lambda *_: action)
    assert any(f.value=='dynamic device' for f in facts)
    assert not any(f.kind in ('backend','automatic_route') for f in facts)
