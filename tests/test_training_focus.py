import pytest
from test_entry_agent import create_app, TestClient, start, settled, scan
from test_goal_text import mac

TEXT='我想训练一个生成天气预报的模型'
FILES={
    'alpha/README.md':'# Weather Forecasting\n## Training\npython fit.py --size 2\npython fit.py --size 3',
    'alpha/fit.py':'pass',
    'beta/README.md':'# Soil Mapping\n## Training\npython run.py',
    'beta/run.py':'pass',
}


@pytest.mark.parametrize('text,opt,answer,expected',[
    (TEXT,True,'select:0',2), (TEXT,False,'select:0',0),
    ('训练 beta',False,'stop',1), ('训练 alpha',False,'stop',2),
    ('训练 alpha 或者 beta',True,'select:0',0),('训练',True,'select:0',0),
    (TEXT,True,'stop',0),(TEXT,True,'select:88',0),(TEXT,True,None,0)])
def test_advice_keeps_choices(tmp_path,text,opt,answer,expected):
    calls=[]
    def choose(ctx,allowed):
        calls.append(ctx)
        if answer is None:
            raise TimeoutError
        return answer
    def reader(url, ref, **opts):
        return scan(files=FILES,**opts)
    app=create_app(tmp_path/'db',tmp_path/'profiles',repository_reader=reader,
                   entry_chooser=choose,local_probe=mac)
    with TestClient(app,base_url='http://localhost') as client:
        tid=start(client,goal_text=text,use_intent_model=opt,single_process=True,inspect_local=True)
        prompt,=settled(client,tid)['interrupts']
        assert len(prompt['options'])==3
        subset=prompt.get('shortlist',[])
        assert len(subset)==expected
        if expected:
            assert subset==[o['stage_id'] for o in prompt['options'] if o['entrypoint'].startswith('beta/' if expected==1 else 'alpha/')]
            assert '训练' in prompt['question']
            assert 'Weather Forecasting' in prompt['options'][0]['hint']
        assert bool(calls)==(opt and text==TEXT)
        if calls:
            assert calls[0]['task']=='training_focus'
            assert 'Weather Forecasting' in str(calls[0]) and '--size' not in str(calls[0])
        count=len(calls)
        other=next(o['stage_id'] for o in prompt['options'] if o['stage_id'] not in subset)
        assert client.post(f'/api/tasks/{tid}/resume',json={'interrupt_id':prompt['id'],
            'action':'select_stage','stage_id':other}).status_code==202
        assert settled(client,tid)['report']['target_stages']==[other]
        assert len(calls)==count


@pytest.mark.parametrize('text,expected',[
    ('训练语音识别模型',1),('别训练这个',0),('训练 alpha 和 beta',0),('只想训练一下模型',0)])
def test_possible_task_descriptions(text,expected):
    from types import SimpleNamespace
    from repopilot.training_focus import focus_training
    p=scan(files=FILES,goal='training')
    calls=[]
    def choose(ctx,allowed):
        calls.append(ctx)
        return 'stop'
    focus_training(p,SimpleNamespace(goal='training',goal_text=text,target_stage_id=None,
                                    single_process=True,allow_input_advice=True),choose)
    assert len(calls)==expected and not p.training_shortlist


def test_explicit_training_selection_never_reopens_choice(tmp_path):
    def reader(url, ref, **opts):
        return scan(files=FILES,**opts)
    def unexpected(*args):
        pytest.fail('Model should not be called')
    app=create_app(tmp_path/'db',tmp_path/'profiles',repository_reader=reader,
                   entry_chooser=unexpected,local_probe=mac)
    with TestClient(app,base_url='http://localhost') as client:
        selected='command:beta/README.md:3'
        tid=start(client,goal_text=TEXT,use_intent_model=True,single_process=True,
                  inspect_local=True,target_stage_id=selected)
        assert settled(client,tid)['report']['target_stages']==[selected]


@pytest.mark.parametrize('text,script,opt', [
    ('我想训练一个看图回答问题的模型', 'Pretrain.py', True),
    ('我想训练一个生成天气预报的模型', 'Forecast.py', True),
    ('我想训练一个生成天气预报的模型', 'Forecast.py', False),
])
def test_specific_training_candidate_needs_confirmation(tmp_path, text, script, opt):
    from test_entry_agent import SOURCE
    calls = []
    def choose(ctx, allowed):
        calls.append(ctx.get('training_request'))
        key = next(k for k, path in ctx['files'].items() if path == script)
        return ('read:' if not ctx['observations'] else 'select:') + key

    def reader(url, ref, **opts):
        return scan(files={script: SOURCE, 'Other.py': SOURCE}, **opts)

    app = create_app(tmp_path/'db', tmp_path/'profiles', repository_reader=reader,
                     entry_chooser=choose, local_probe=mac)
    with TestClient(app, base_url='http://localhost') as client:
        tid = start(client, goal_text=text, use_intent_model=opt, single_process=True, inspect_local=True)
        state = settled(client, tid)
        assert len(state['interrupts']) == 1
        prompt, = state['interrupts']
        assert prompt['kind'] == 'target_stage'
        assert [o['entrypoint'] for o in prompt['options']] == [script]
        assert calls == [text if opt else None] * 2
        assert client.post(f'/api/tasks/{tid}/resume', json={
            'interrupt_id': prompt['id'], 'action': 'finish'}).status_code == 202
        assert settled(client, tid)['report']['target_stages'] == []


def test_first_training_read_exposes_whole_menu_without_partial_previews(monkeypatch):
    import json
    from unittest.mock import Mock
    from repopilot.entry_agent import local_model

    connection = Mock()
    connection.getresponse.side_effect = TimeoutError
    monkeypatch.setattr('repopilot.entry_agent.HTTPConnection', lambda *a, **kw: connection)
    paths = {str(i): f'task_{i}.py' for i in range(9)}
    allowed = [f'read:{i}' for i in paths] + ['stop']
    ctx = dict(training_request=TEXT, files=paths, allowed=allowed,
               observations={}, previews={'0': 'first script'})
    with pytest.raises(TimeoutError):
        local_model('fake')(ctx, allowed)
    payload = json.loads(connection.request.call_args.args[2])
    assert json.loads(payload['messages'][-1]['content']) == {
        'training_request': TEXT, 'files': paths, 'allowed': allowed}


def test_keep_multiple_training_loops_without_uninvoked_helpers(tmp_path):
    code = """def fit(optimizer):
    for batch in batches:
        loss.backward()
        optimizer.step()
def launch():
    if args.enabled:
        result = fit(opt)
if __name__ == '__main__':
    launch()
"""
    files = {'Climate.py': code, 'Weather.py': code,
             'Unused.py': code.replace('result = fit(opt)', 'pass'),
             'NoStep.py': code.replace('optimizer.step()', 'scheduler.step()')}
    def reader(url, ref, **opts):
        return scan(files=files, **opts)
    app = create_app(tmp_path/'db', tmp_path/'profiles', repository_reader=reader,
                     entry_chooser=lambda *_: 'stop', local_probe=mac)
    with TestClient(app, base_url='http://localhost') as client:
        tid = start(client, goal_text=TEXT, use_intent_model=True, single_process=True, inspect_local=True)
        prompt, = settled(client, tid)['interrupts']
        assert [o['entrypoint'] for o in prompt['options']] == ['Climate.py', 'Weather.py']
