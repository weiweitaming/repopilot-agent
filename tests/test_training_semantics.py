import pytest
from test_entry_agent import scan, analyze_stages
from repopilot.stage_analyzer import parse_command

LOOP = """opt = torch.optim.Adam(model.parameters())
for epoch in range(epochs):
    for batch in batches:
        opt.zero_grad()
        loss.backward()
        opt.step()
"""
CLI = """import argparse
def run():
    p = argparse.ArgumentParser()
    p.add_argument('--do_train', action='store_true')
    args = p.parse_args()
    if args.do_train:
        optim = AdamW(params)
        for batch in loader:
            loss.backward()
            if ready:
                optim.step()
if __name__ == '__main__':
    run()
"""
DOC = 'python job.py --do_train --do_eval --data $DATA --steps ${STEPS}'


def investigate(code):
    def choose(ctx, actions):
        return next((a for a in actions if a.startswith(('select:', 'read:'))), 'stop')
    p = scan(choose, {'job.py':code}, goal='training',single_process=True)
    return analyze_stages(p).stages


def test_nested_top_level_updates():
    stage, = investigate(LOOP)
    assert stage.entrypoint=='job.py' and stage.evidence.line_start==5


@pytest.mark.parametrize('code', [
    LOOP.replace('range(epochs)','range(0)'), LOOP.replace('opt.step()', 'scheduler.step()'),
    LOOP.replace('loss.backward()', 'break'), LOOP.replace('opt.step()', 'if False: opt.step()'),
    LOOP.replace('opt.step()', 'opt = other\n        opt.step()'),
    LOOP.replace('opt.step()', 'def hidden(): opt.step()'),
    LOOP.replace('opt.step()', 'continue\n        opt.step()'),
    LOOP.replace('loss.backward()', 'pass'), LOOP.replace('torch.optim.Adam','FakeScheduler')])
def test_weak_loop_not_training(code):
    assert not investigate(code)


@pytest.mark.parametrize('mode',['--mode test','--mode=test','--mode predict','--mode train --mode test'])
def test_conflicting_mode(mode):
    p=scan(files={'README.md':'## Training\npython job.py --mode train\npython job.py '+mode,
                  'job.py':'pass'})
    assert [s.command for s in analyze_stages(p).stages if s.kind=='training']==['python job.py --mode train']


def template(cmd=DOC, source=CLI, **extra):
    return scan(files={'task/README.md':cmd,'task/job.py':source,**extra})


def test_unexpanded_command_records_only_the_script():
    assert parse_command(DOC) is None
    p=template()
    stage,=analyze_stages(p).stages
    assert stage.kind=='training' and stage.entrypoint=='task/job.py' and stage.command is None
    assert not stage.inputs and not stage.outputs
    fact,=[f for f in p.startup[stage.stage_id] if f.value=='training template']
    assert fact.kind=='unresolved' and fact.evidence.path=='task/README.md'
    assert {4,6,9,11}<={e.line_start for e in fact.trace}


@pytest.mark.parametrize('cmd', [DOC+' && echo bad',DOC+' $(run)',DOC.replace('job.py','../job.py'),
    DOC.replace('--do_train','--do_test'), DOC+' --mode test', DOC.replace('--do_train','-- --do_train')])
def test_invalid_template(cmd):
    assert not analyze_stages(template(cmd)).stages


@pytest.mark.parametrize('code', [CLI.replace('args.do_train','args.do_test'),CLI.replace('loss.backward()','pass'),
    CLI.replace('store_true','store_false'),CLI.replace('optim.step()','scheduler.step()'),
    CLI.replace('    run()','    pass')])
def test_template_needs_source_proof(code):
    assert not analyze_stages(template(source=code)).stages


def test_ambiguous_template():
    assert not analyze_stages(template(**{'job.py':CLI})).stages


CONVERT = """if __name__ == '__main__':
    args = parse_args()
    with open(source, 'r') as f:
        data = f.readlines()
    with open(dest, 'w') as out:
        json.dump(data,out)
"""


def test_conversion_is_not_training():
    assert not investigate(CONVERT)
    assert investigate(CONVERT+'    model.fit(data)\n')


def test_export_before_read_is_not_conversion_proof():
    assert investigate("""if __name__ == '__main__':
    json.dump(metrics, out)
    f = open(path, 'r')
""")


def test_conversion_rejection_points_to_earlier_read():
    def choose(ctx, actions):
        return next((a for a in actions if a.startswith(('select:', 'read:'))), 'stop')
    p=scan(choose, {'job.py':CONVERT+'    log = open(path, "r")\n'}, goal='training',single_process=True)
    check, = [e for e in p.tool_events if e.action=='核对候选用途']
    assert [s.line_start for s in check.sources]==[3,6]


def test_rebound_args_not_template_proof():
    assert not analyze_stages(template(source=CLI.replace('    if args.', '    args = other\n    if args.'))).stages


def test_distinct_training_examples_keep_directory_context():
    files = {'README.md':'$ cd a/\n$ python3 job.py\n$ cd b/\n$ python3 job.py',
             'a/job.py':LOOP,'b/job.py':LOOP}
    p=scan(files=files,goal='training',single_process=True)
    stages=analyze_stages(p).stages
    assert [s.entrypoint for s in stages]==['a/job.py','b/job.py']
    for s in stages:
        assert not s.command
        assert any(f.value=='training directory' for f in p.startup[s.stage_id])


@pytest.mark.parametrize('cd',['cd ../a', 'cd /a', 'cd a && echo unsafe', 'cd $HOME/a', 'cd a\necho next'])
def test_no_implicit_working_directory(cd):
    p=scan(files={'README.md':cd+'\npython job.py','a/job.py':LOOP},goal='training')
    assert not analyze_stages(p).stages
