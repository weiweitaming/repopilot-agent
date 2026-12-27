import pytest
from test_entry_agent import scan, analyze_stages

TOP = """import argparse
parser = argparse.ArgumentParser()
opts = parser.parse_args()
pipe = Pipeline.from_pretrained('demo')
pipe = pipe.to(device)
for x in inputs:
    result = pipe(x).images[0]
"""
CLI = """import argparse
def generate_samples():
    model = tools.load_networks(path)
    for x in data:
        result = model.run(x)
def main():
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest='cmd')
    subs.add_parser('generate-samples')
    args = parser.parse_args()
    kw = vars(args)
    mode = kw.pop('cmd')
    handlers = {'generate-samples': 'driver.generate_samples'}
    tools.submit_run(config, handlers[mode], **kw)
if __name__ == '__main__':
    main()
"""


def choose(context, allowed):
    return next(a for a in ('review:0', 'select:0', 'read:0', 'stop') if a in allowed)


def test_review_pipeline():
    p = scan(choose, {'driver.py': TOP}, single_process=True)
    stage, = analyze_stages(p).stages
    assert stage.kind == 'inference' and stage.command is None
    assert any({3, 4, 7} <= {s.line_start for s in e.sources} for e in p.tool_events)


@pytest.mark.parametrize('replacement', ['pipe = other', 'pipe.train()', 'loss.backward()', 'del pipe'])
def test_no_invalid_pipeline(replacement):
    assert not analyze_stages(scan(choose, {'driver.py': TOP.replace('pipe = pipe.to(device)', replacement)})).stages


def test_factory_requires_usage():
    p = scan(choose, {'api.py': 'def create_model():\n    return Model()\n'})
    assert not analyze_stages(p).stages
    assert any(e.status == 'unknown' and 'create_model' in e.detail and e.sources for e in p.tool_events)


def dispatch(code):
    return scan(choose, {'driver.py': code, 'README.md':
        '# Training\n```bash\npython driver.py generate-samples --seed 1\n```\n'}, single_process=True)


def test_documented_dispatch():
    p = dispatch(CLI)
    assert [s.kind for s in analyze_stages(p).stages] == ['inference']
    assert any({('README.md', 3), ('driver.py', 9), ('driver.py', 13), ('driver.py', 14)}
               <= {(s.path, s.line_start) for s in e.sources} for e in p.tool_events)


@pytest.mark.parametrize('old,new', [('driver.', 'other.'), ('[mode]', '[other]'),
    ("pop('cmd')", "pop('other')"), ('model.run', 'model.train'), ('main()\n', 'other()\n')])
def test_bad_dispatch(old, new):
    assert not any(s.kind == 'inference' for s in analyze_stages(dispatch(CLI.replace(old, new))).stages)
