from test_entry_agent import scan
import pytest

TRAIN = """def fit():
    while True:
        loss.backward()
        optim.step()
if __name__ == '__main__':
    fit()
"""
DATA = """import lmdb
import fire
def build():
    env = lmdb.open(path)
    with env.begin(write=True) as tx:
        tx.put(key,data)
if __name__ == '__main__':
    fire.Fire(build)
"""
PAIR = """import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--face', required=True)
parser.add_argument('--audio', required=True)
args = parser.parse_args()
def run():
    process(args.face, args.audio)
if __name__ == '__main__':
    run()
"""
LINEAR = """import torch.nn as nn
def run():
    linear_classifier = nn.Linear(16, 3)
    model.eval()
    for epoch in epochs:
        validate(loader, model, linear_classifier)
if __name__ == '__main__':
    run()
"""


def choose(ctx, allowed):
    if ctx.get('task')=='compare_entries':
        assert len(ctx['files']) == 2
        return next((k for k in allowed if k.startswith('select:') and ctx['files'][k]['path']=='good.py'),'stop')
    return 'stop'


def compare(goal, good, other, chooser=choose, **opts):
    doc='## '+goal.title()+'\npython bad.py\npython good.py\n'
    return scan(chooser,{'README.md':doc,'bad.py':other,'good.py':good},goal=goal,single_process=True,**opts)


def test_training_not_dataset():
    p=compare('training',TRAIN,DATA)
    assert p.reviewed_stage_id=='command:README.md:3'
    assert any(e.action=='比较候选入口' and {'good.py','bad.py'} <= {s.path for s in e.sources} for e in p.tool_events)


@pytest.mark.parametrize('goal,code,other,focus',[
    ('evaluation',LINEAR,LINEAR.replace('linear_classifier','network').replace('nn.Linear(16, 3)','Net()'),'linear_eval'),
    ('inference',PAIR,PAIR.replace('face','filelist'),'face_audio'),
])
def test_specific_vs_general(goal,code,other,focus):
    broad=compare(goal,code,other)
    assert broad.reviewed_stage_id is None
    assert any(e.action=='比较候选入口' for e in broad.tool_events)
    specific=compare(goal,code,other,focus=focus)
    assert specific.reviewed_stage_id=='command:README.md:3'
    assert not compare(goal,code,code,focus=focus).reviewed_stage_id


@pytest.mark.parametrize('other',[TRAIN, 'pass', DATA.replace('lmdb.open','other.open')])
def test_unclear_other(other):
    assert not compare('training',TRAIN,other).reviewed_stage_id


@pytest.mark.parametrize('chooser',[None,lambda *_:'stop',lambda *_:'select:0',lambda *_:'select:99'])
def test_choice_cannot_override(chooser):
    assert not compare('training',TRAIN,DATA,chooser).reviewed_stage_id


def test_name_alone_does_not_prove_linear():
    p=compare('evaluation',LINEAR.replace('nn.Linear(16, 3)','Unknown()'),
              LINEAR.replace('linear_classifier','other').replace('nn.Linear(16, 3)','Net()'),focus='linear_eval')
    assert not p.reviewed_stage_id


def test_overwritten_head():
    p=compare('evaluation',LINEAR.replace('model.eval()', 'linear_classifier = Net()'),
              LINEAR.replace('linear_classifier','other').replace('nn.Linear(16, 3)','Net()'),focus='linear_eval')
    assert not p.reviewed_stage_id


def test_dead_training():
    p=compare('training',TRAIN.replace('    while','    return\n    while'),DATA)
    assert not p.reviewed_stage_id


@pytest.mark.parametrize('text',['非线性分类评测','不做线性分类评测','线性分类或者半监督评测'])
def test_focus_rejects_ambiguous(text):
    from repopilot.entry_compare import entry_focus
    assert entry_focus(text,'evaluation') is None


@pytest.mark.parametrize('text,explicit,expected',[
    ('用人脸和音频做推理',None,'command:README.md:3'),
    ('用人脸和音频做推理','command:README.md:2','command:README.md:2'),
    ('推理',None,None),
])
def test_goal_text_api(tmp_path,text,explicit,expected):
    from test_entry_agent import create_app, TestClient, start, settled
    from test_goal_text import mac
    def reader(url, ref, **opts):
        return scan(files={'README.md':'## Inference\npython bad.py\npython good.py\n',
                           'bad.py':PAIR.replace('face','filelist'),'good.py':PAIR}, **opts)
    app=create_app(tmp_path/'db', tmp_path/'profiles', repository_reader=reader,
                   entry_chooser=choose, local_probe=mac)
    with TestClient(app,base_url='http://localhost') as client:
        task=settled(client,start(client,goal_text=text,single_process=True,
                                  target_stage_id=explicit,inspect_local=True))
        if expected:
            assert task['report']['target_stages']==[expected]
        else:
            assert task['interrupts'][0]['kind']=='target_stage'
