import pytest
from test_entry_agent import scan
from repopilot.environment_models import EnvironmentProfile
from repopilot.feasibility_engine import startup_check

CLI = """import argparse
from ops import render as show
if __name__ == "__main__":
    flags = argparse.ArgumentParser()
    flags.add_argument("--device", default="cpu", type=str)
    ns = flags.parse_args()
    dest = ns.device
    show(frame, where=dest)
"""
OPS = """def render(x, where='cuda'):
    x.to(where)
"""
SPAWN = """import torch
from ops import work as run
def launch():
    count = torch.cuda.device_count()
    torch.multiprocessing.spawn(run, (), count)
if __name__ == "__main__":
    launch()
"""
WORK = """import torch
def work(index):
    torch.cuda.set_device(index)
    model.cuda(index)
"""


def first(context, allowed):
    return allowed[0]


def review(source, ops, choose=first, args=''):
    p = scan(choose, {'README.md':'python infer.py'+args, 'infer.py':source, 'ops.py':ops})
    return p, p.startup['command:README.md:1']


def test_follow_flag_to_imported_parameter():
    p, facts = review(CLI, OPS)
    device = EnvironmentProfile(device_type='local', device_id='mac', cuda=False, mps=True)
    checks = [startup_check(f,device) for f in facts]
    c, = [c for c in checks if c.selected_backend == 'cpu']
    assert c.route_mode == 'default' and c.evidence.line_start == 5
    assert {('infer.py', i) for i in [2,6,7,8]} | {('ops.py',2)} <= {(e.path,e.line_start) for e in c.trace}
    assert not any(f.value == 'dynamic device' for f in facts)
    assert any(e.action == '核验调用链' for e in p.tool_events)


def test_spawn_to_imported_worker():
    p, facts = review(SPAWN, WORK)
    item, = [f for f in facts if f.kind=='backend' and f.value=='cuda']
    assert item.evidence.path=='ops.py' and item.evidence.line_start in (3,4)
    assert {2,4,5,7} <= {e.line_start for e in item.trace if e.path=='infer.py'}
    assert any(f.kind=='unresolved' and 'spawn' in f.value for f in facts)


@pytest.mark.parametrize('source,ops', [(SPAWN, WORK),(CLI,OPS)])
@pytest.mark.parametrize('choose', [None, lambda *_:'stop', lambda *_:'trace:999'])
def test_cannot_skip_review(source,ops,choose):
    _, facts=review(source,ops,choose)
    assert not any(f.kind in ('backend','cli_backend') for f in facts)


@pytest.mark.parametrize('source,ops,args', [
    (CLI, OPS, ' --device cuda'),
    (CLI.replace('dest = ns.device', 'ns.device = other\n    dest = ns.device'), OPS, ''),
    (CLI.replace('dest = ns.device', 'dest = other'), OPS, ''),
    (CLI.replace('show(frame', 'dest = other\n    show(frame'), OPS, ''),
    (CLI, OPS.replace('    x.to','    where = override\n    x.to'), ''),
    (CLI, OPS.replace('    x.to', '    if enabled: x.to'), ''),
    (CLI.replace('flags.parse_args()', 'flags.parse_args(argv)'), OPS, ''),
    (SPAWN.replace('    launch()', '    pass'), WORK, ''),
    (SPAWN.replace('spawn(run', 'spawn(other'), WORK, ''),
    (SPAWN.replace('    torch.multiprocessing', '    if enabled: torch.multiprocessing'), WORK, ''),
    (SPAWN.replace('(), count', '(), 0'), WORK, ''),
    (SPAWN.replace('    count =', '    run = other\n    count ='), WORK, ''),
    (SPAWN, WORK.replace('    torch.cuda', '    return\n    torch.cuda'), ''),
    (SPAWN, WORK.replace('def work', '@replace\ndef work'), ''),
])
def test_not_proven(source,ops,args):
    _, facts = review(source,ops,args=args)
    assert not any(f.kind in ('backend','cli_backend') for f in facts)


@pytest.mark.parametrize('source,ops', [
    (SPAWN.replace('launch():', 'launch(run=None):'),WORK),
    (SPAWN.replace('launch():', 'launch(torch=None):'),WORK),
    (SPAWN,WORK.replace('work(index):','work(index, torch=None):')),
    (SPAWN,WORK.replace('    torch.cuda','    if skip: return\n    torch.cuda')),
    (CLI,OPS.replace('    x.to','    if skip: return\n    x.to')),
    (CLI+ '    show(frame, where=other)\n',OPS),
    (CLI.replace('    show(frame', '    if skip: return_early()\n    show(frame').replace('    show(frame', '    if skip: raise RuntimeError()\n    show(frame'),OPS),
])
def test_ambiguous_or_skipped(source,ops):
    _, facts = review(source,ops)
    assert not any(f.kind in ('backend','cli_backend') for f in facts)


def test_local_worker_and_forwarded_default():
    source = SPAWN.replace('from ops import work as run', WORK.replace('import torch\n','').replace('work(', 'run('))
    _, facts=review(source,'')
    assert any(f.kind=='backend' and f.value=='cuda' for f in facts)
    source = CLI.replace('from ops import render as show', OPS.replace('render(', 'show('))
    _, facts=review(source,'')
    assert any(f.kind=='cli_backend' and f.value=='cpu' for f in facts)
