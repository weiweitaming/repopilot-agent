import pytest
from test_entry_agent import scan, analyze_stages

APP = """def main():
    launch(config, func=train)
if __name__ == '__main__':
    main()
"""
TOP = """from tools import Network
args = options.parse()
net = Network(args)
net.eval()
for batch in dataset:
    output = net(batch, mode='inference')
"""


def test_retry_uses_documented_file_and_preserves_ids():
    files = {'README.md':'## Usage\npython worker.py [INPUT]', 'worker.py':APP,
             'component.py':'def train(): pass', 'other.py':APP}
    seen = []
    def choose(ctx, allowed):
        seen.append(ctx)
        if len(seen)==1:
            return 'read:1'
        if len(seen)==2:
            assert 'select:0' not in allowed
            assert list(ctx.get('documented_retry',{})) == ['0']
            return 'read:0'
        return 'select:0'
    p=scan(choose,files,goal='training',single_process=True)
    stage,=analyze_stages(p).stages
    assert stage.entrypoint=='worker.py' and not stage.command
    assert len(seen)==3
    assert any({('worker.py',3),('README.md',2)} <= {(e.path,e.line_start) for e in t.sources}
               for t in p.tool_events)


@pytest.mark.parametrize('command',['python ../worker.py','python worker.py && echo hi',
                                     'python somewhere/worker.py','python x.py --input worker.py'])
def test_no_false_documentation(command):
    def choose(ctx,allowed):
        assert not ctx.get('documented_retry')
        return 'read:'+next(k for k,p in ctx['files'].items() if p=='component.py') if not ctx['observations'] else 'stop'
    p=scan(choose,{'README.md':command,'worker.py':APP,'component.py':'pass'})
    assert not p.reviewed_stage_id


def replay(source, doc='python batch.py --config [PATH]'):
    steps=iter(['read:0','review:0','select:0'])
    return scan(lambda ctx,allowed:next(steps),{'README.md':doc,'batch.py':source},single_process=True)


def test_documented_top_level_review():
    p=replay(TOP)
    stage,=analyze_stages(p).stages
    assert stage.entrypoint=='batch.py' and not stage.command
    assert any({('README.md',1),('batch.py',3),('batch.py',4),('batch.py',6)}
               <= {(s.path,s.line_start) for s in e.sources} for e in p.tool_events)


@pytest.mark.parametrize('code', [TOP.replace('net.eval()', 'other.eval()'), TOP.replace('inference','training'),
    TOP.replace('output =','break\n    output ='), TOP.replace('net.eval()', 'net.eval()\nnet=Other()'),
    TOP.replace('net.eval()', 'net.eval()\nnet.train()'),TOP.replace('output =','if False: output =')])
def test_no_weak_review(code):
    assert not analyze_stages(replay(code)).stages


def test_undocumented_top_level():
    assert not analyze_stages(replay(TOP,'')).stages


@pytest.mark.parametrize('slot', ['[kind]_base', '[dataset_mode]', '[a-z]', '[*]'])
def test_command_argument_slots(slot):
    from repopilot.entry_review import documented_scripts
    files={'README.md':'python batch.py --name '+slot,'batch.py':TOP}
    docs= documented_scripts(scan(files=files),files)
    assert ('batch.py' in docs) == (slot in ('[kind]_base','[dataset_mode]'))
