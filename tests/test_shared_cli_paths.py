import pytest
from test_entry_agent import scan, analyze_stages
from test_review_paths import pick

SOURCE = """import argparse
from loaders import resolve
def options():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights-file', default='models/demo.pt', type=str)
    return parser.parse_args()
if __name__ == '__main__':
    cfg = options()
    params = resolve(cfg.weights_file)
    net.load_state_dict(params['net'])
"""


def inputs(code=SOURCE, args=''):
    profile = scan(files={'infer.py': code, 'README.md': 'python infer.py' + args})
    stage, = analyze_stages(profile).stages
    return stage.inputs, profile.startup[stage.stage_id]


def test_loader_default():
    items, facts = inputs()
    item, = items
    assert item.path == 'models/demo.pt' and item.option == '--weights-file'
    fact, = [f for f in facts if f.kind == 'input']
    assert {5, 6, 8, 9, 10} <= {e.line_start for e in [fact.evidence, *fact.trace]}


@pytest.mark.parametrize('old,new', [
    ('params[', 'other['), ('    net.load', '    params = other\n    net.load'),
    ('    params =', '    cfg.weights_file = other\n    params ='),
    ('return parser', 'parser.set_defaults(weights_file=other)\n    return parser'),
    ('models/demo.pt','../demo.pt'), ('models/demo.pt', 'https://example.org/demo.pt'),
    ('load_state_dict','predict'), ('options():','options(x):'),
    ('    params =', '    mutate(cfg)\n    params ='),
    ('    return parser', '    if condition: return other\n    return parser'),
])
def test_unproven(old, new):
    assert not inputs(SOURCE.replace(old, new))[0]


def test_override():
    assert not inputs(args=' --weights-file other.pt')[0]


TRAIN = """import argparse
import torch
parser = argparse.ArgumentParser()
parser.add_argument('--resume', action='store_true')
args = parser.parse_args()
device = 'cuda' if torch.cuda.is_available() else 'cpu'
net.to(device)
if args.resume:
    state = torch.load('last.pt')
for epoch in range(10):
    train(epoch)
"""
GEN = """import argparse
import torch
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--network', required=True)
    args = p.parse_args()
    generate(**vars(args))
if __name__ == '__main__':
    main()
"""


def candidates(code, goal, args):
    file = 'train.py' if goal == 'training' else 'infer.py'
    docs = '\n'.join('python ' + file + ' ' + a for a in args)
    p = scan(pick, {file: code, 'README.md': docs}, goal=goal, single_process=True)
    return [(s, p.startup[s.stage_id]) for s in analyze_stages(p).stages if s.discovery=='model_candidate']


@pytest.mark.parametrize('code,goal,args', [
    (TRAIN, 'training', ['', '--resume --lr=0.01']),
    (GEN, 'inference', ['--network=https://example.org/a.pkl --seeds=1', '--network=https://example.org/b.pkl --seeds=2']),
])
def test_common_only(code, goal, args):
    (stage, facts), = candidates(code, goal, args)
    assert not stage.command and not stage.inputs
    assert any(f.value == goal + ' variant' and len(f.trace) == 2 for f in facts)
    if goal == 'training':
        assert any(f.kind == 'automatic_route' for f in facts)


@pytest.mark.parametrize('code,goal,args', [
    (TRAIN, 'training', ['', '--eval']),
    (TRAIN.replace('args.resume', 'other.resume'), 'training', ['', '--resume']),
    (GEN, 'inference', ['--network=a.pkl --seeds=1','--network=b.pkl --seeds=2']),
    (GEN, 'inference', ['--network=https://example.org/a.pkl --seeds=1','--other=2']),
])
def test_no_shared(code, goal, args):
    assert not candidates(code, goal, args)


@pytest.mark.parametrize('old,new', [
    ('    params =', '    resolve = other\n    params ='),
    ('    net.load', "    del params['net']\n    net.load"),
    ('    params =', '    if skip: return_early()\n    cfg = other\n    params ='),
    ('    net.load', "    params['net'] = different\n    net.load"),
])
def test_replaced_resolver_or_state(old, new):
    assert not inputs(SOURCE.replace(old, new))[0]


def test_conflicting_cli_modes():
    args = ['--network=https://example.org/a.pkl --seeds=1', '--network=https://example.org/b.pkl --seeds=2 --task=train']
    assert not candidates(GEN, 'inference', args)
