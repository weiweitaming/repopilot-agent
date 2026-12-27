import json
import pytest
from repopilot.entry_agent import local_model
from test_entry_agent import scan, analyze_stages

DISPLAY = """import json
def start():
    predictions = json.load(f)
    canvas.draw_predictions(predictions)
if __name__ == '__main__':
    start()
"""
CONVERT = """import h5py
import torch
if __name__ == '__main__':
    with h5py.File(args.source) as f:
        data = f['items']
    torch.save(data, args.dest)
"""
RUN = """def run():
    net.predict(batch)
if __name__ == '__main__':
    run()
"""


def test_retry_keeps_original_action_space(monkeypatch):
    captured = {}
    class Fake:
        def __init__(self,*args,**kwargs): pass
        def request(self, method, path, body, headers):
            captured.update(json.loads(body))
        def getresponse(self): raise TimeoutError
        def close(self): pass
    monkeypatch.setattr('repopilot.entry_agent.HTTPConnection',Fake)
    actions=['read:0','read:9','stop']
    ctx=dict(goal='inference',files={'0':'viz.py','9':'run.py'},documented_retry={'0':{}},allowed=actions)
    with pytest.raises(TimeoutError):
        local_model('fake')(ctx,actions)
    assert set(captured['format']['properties']['action']['enum']) == set(actions)
    assert 'run.py' in captured['messages'][-1]['content']


@pytest.mark.parametrize('goal,source', [('training',CONVERT),('inference',DISPLAY),
    ('inference', DISPLAY.replace('    predictions', '    if False: net.predict(x)\n    predictions')),
    ('inference', DISPLAY+'\ndef unused(): net.predict(x)')])
def test_auxiliary_cannot_be_selected(goal, source):
    def choose(ctx, actions):
        assert 'select:0' not in actions
        return 'read:0' if 'read:0' in actions else 'stop'
    p=scan(choose,{'job.py':source},goal=goal,single_process=True)
    assert not analyze_stages(p).stages
    assert any(e.action=='核对候选用途' and len(e.sources)>=2 for e in p.tool_events)


@pytest.mark.parametrize('goal,source',[
    ('inference',DISPLAY.replace('canvas.draw', 'net.predict(image)\n    canvas.draw')),
    ('training', CONVERT.replace('torch.save','optimizer.step()\n    torch.save'))])
def test_mixed_activity_not_vetoed(goal,source):
    steps=iter(['read:0','select:0'])
    p=scan(lambda *_:next(steps),{'job.py':source},goal=goal,single_process=True)
    assert analyze_stages(p).stages[0].entrypoint=='job.py'


def test_recover_after_rejecting_display():
    steps=iter(['read:0','read:1','select:1'])
    def choose(ctx, actions):
        if ctx.get('failure'):
            assert 'predict' in str(ctx['task_calls']['1'])
            assert 'select:0' not in actions
        return next(steps)
    p=scan(choose,{'README.md':'python aux.py [INPUT]','aux.py':DISPLAY,'job.py':RUN},single_process=True)
    assert analyze_stages(p).stages[0].entrypoint=='job.py'


@pytest.mark.parametrize('arg,expected', [('func=train',True),('fn=train_one_epoch',True),
    ('func="train"',False),('func=report',False),('label=train',False)])
def test_callback_is_a_clue_only_for_an_explicit_callable_slot(arg,expected):
    import ast
    from repopilot.entry_activity import activity
    source = f"""def start():
    if options.enabled:
        submit(cfg, {arg})
if __name__ == '__main__':
    start()
"""
    clues, mismatch = activity(ast.parse(source),'training')
    assert not mismatch and bool(clues)==expected
    if expected:
        assert list(clues.values())==[3]


def test_strong_agreement_highlights_read_action_without_removing_alternatives(monkeypatch):
    captured = {}
    class Fake:
        def __init__(self,*args,**kwargs): pass
        def request(self, method, path, body, headers):
            captured.update(json.loads(body))
        def getresponse(self): raise TimeoutError
        def close(self): pass
    monkeypatch.setattr('repopilot.entry_agent.HTTPConnection',Fake)
    actions = ['read:1','read:7','stop']
    ctx = dict(goal='training',files={'1':'worker.py','7':'entry.py'},documented_retry={'7':{}},
               task_calls={'7':['submit(func=train)']},allowed=actions)
    with pytest.raises(TimeoutError):
        local_model('fake')(ctx,actions)
    assert set(captured['format']['properties']['action']['enum']) == set(actions)
    assert json.loads(captured['messages'][-1]['content'])['recommended_read']=='read:7'
