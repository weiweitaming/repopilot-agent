import pytest

from test_entry_agent import scan
from repopilot.stage_analyzer import find_stages, parse_command

SOURCE = """import torch
from toolkit import Engine
torch.set_grad_enabled(False)
if __name__ == '__main__':
    engine = Engine(config).eval().to(device)
    for sample in samples:
        if use_model:
            result = engine(sample)
"""


def documented(files):
    p = scan(files=files)
    return [s for s in find_stages(p)[0] if s.discovery == 'documented_command']


def test_relative_command_and_continuation():
    command = '$ ./tools/render.py --input "two words.txt"'
    assert parse_command(command) == ('tools/render.py', ['--input', 'two words.txt'])
    stages = documented({'README.md': '## Inference\n$ ./tools/render.py ' + chr(92) + '\n --input "two words.txt"',
                         'tools/render.py': 'raise RuntimeError()'})
    stage, = stages
    assert (stage.entrypoint, stage.evidence.line_start, stage.evidence.line_end) == ('tools/render.py', 2, 3)
    assert stage.inputs[0].path == 'two words.txt'


@pytest.mark.parametrize('cmd', ['./../x.py','./a/../../x.py','./x.py && echo unsafe',
                                 './x.py | tail','./x.py $(whoami)','./x.py >output','./x.py; echo'])
def test_nonliteral_command(cmd):
    assert parse_command(cmd) is None


@pytest.mark.parametrize('paths', [[], ['tool.py','docs/tool.py'], ['tool.py'], ['docs/tool.py']])
def test_resolve_existing_unique_script(paths):
    stages = documented({'docs/README.md':'## Inference\n./tool.py', **dict.fromkeys(paths,'pass')})
    assert [s.entrypoint for s in stages] == (paths if len(paths)==1 else [])


def test_direct_inference_and_evaluation_do_not_merge():
    p = scan(files={'README.md':'## Output\n./alpha.py\n./beta.py\n## Evaluation\n./alpha.py --eval',
                    'alpha.py':SOURCE, 'beta.py':SOURCE})
    assert [(s.entrypoint,s.kind) for s in find_stages(p)[0]] == [
        ('alpha.py','inference'),('beta.py','inference'),('alpha.py','evaluation')]
    assert {e.line_start for ev in p.tool_events for e in ev.sources if e.path=='alpha.py'} >= {3,5,8}


@pytest.mark.parametrize('change', [
    ('engine(sample)', 'other(sample)'), ('if use_model:', 'if False:'),
    ('    for sample', '    engine = other\n    for sample'),
    ('result = engine(sample)', 'def hidden(): return engine(sample)'),
    ('torch.set_grad_enabled(False)', 'torch.set_grad_enabled(True)'),
    ('    for sample', '    raise SystemExit\n    for sample'),
    ('    for sample', '    engine.train()\n    for sample'),
])
def test_no_proof(change):
    assert not documented({'README.md':'## Output\n./alpha.py', 'alpha.py':SOURCE.replace(*change)})


def test_confirm_documented_variant(tmp_path):
    from test_entry_agent import create_app, TestClient, start, settled
    from test_goal_text import mac
    def reader(url, ref, **opts):
        return scan(files={'README.md':'## Batch\n./alpha.py\n## Live\n./beta.py',
                           'alpha.py':SOURCE, 'beta.py':SOURCE}, **opts)
    app = create_app(tmp_path/'db', tmp_path/'profiles', repository_reader=reader,
                     entry_chooser=lambda *_: 'stop', local_probe=mac)
    with TestClient(app, base_url='http://localhost') as client:
        tid = start(client, single_process=True, inspect_local=True)
        prompt, = settled(client, tid)['interrupts']
        first, second = prompt['options']
        assert 'Batch' in first['hint'] and 'README.md:2' in first['hint']
        assert 'Live' in second['hint'] and not second.get('suggested')
        assert client.post(f'/api/tasks/{tid}/resume', json=dict(interrupt_id=prompt['id'],
            action='select_stage', stage_id=second['stage_id'])).status_code == 202
        assert settled(client, tid)['report']['target_stages'] == ['command:README.md:4']
