import pytest
from test_entry_agent import TestClient, create_app, scan, settled, start
from test_goal_text import mac

ENTRY = """from core_pretrain import epoch as fit
def main():
    for i in range(10):
        fit(model, optimizer)
if __name__ == '__main__':
    main()
"""
CORE = """def epoch(model, optimizer):
    model.train()
    for batch in loader:
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
"""


def analyze(tmp_path, entry=ENTRY, engine=CORE, extra=None, text='我要做预训练'):
    files = {'run_pretrain.py':entry, 'core_pretrain.py':engine,
             'finetune.py':"if __name__ == '__main__':\n    main()", **(extra or {})}
    def reader(url, ref, **opts):
        return scan(files=files, **opts)
    app = create_app(tmp_path/'db', tmp_path/'profiles', repository_reader=reader, local_probe=mac)
    with TestClient(app, base_url='http://localhost') as client:
        tid = start(client, goal_text=text, single_process=True, inspect_local=True)
        return settled(client, tid)


def test_verified_loop_selects_for_static_evaluation(tmp_path):
    state = analyze(tmp_path)
    assert not any(i['kind']=='target_stage' for i in state['interrupts'])
    report = state['report']
    assert report['target_stages'] == ['script:run_pretrain.py']
    event, = [e for e in report['decision_log'] if e['action']=='核对训练子任务']
    assert {s['path'] for s in event['sources']} == {'run_pretrain.py','core_pretrain.py'}
    assert report['devices'][0]['startup_validation'] == 'not_run'


@pytest.mark.parametrize('changes', [
    {'entry': ENTRY.replace('core_pretrain','core_finetune'), 'extra':{'core_finetune.py':CORE}},
    {'entry': ENTRY.replace('main():','main():\n    fit = other')},
    {'engine': CORE.replace('optimizer.step()', 'scheduler.step()')},
    {'engine': CORE.replace('model.train()', 'model.eval()')},
    {'entry': ENTRY.replace('fit(model, optimizer)', 'fit(model)')},
    {'extra':{'core_pretrain/__init__.py':CORE}},
    {'extra':{'other_pretrain.py':ENTRY}},
    {'extra':{'README.md':'python run_pretrain.py --size 2\npython run_pretrain.py --size 4'}},
    {'text':'预训练后再微调'},
])
def test_ambiguous_training_evidence_still_requires_selection(tmp_path, changes):
    prompt, = analyze(tmp_path, **changes)['interrupts']
    assert prompt['kind']=='target_stage'
    assert len(prompt['options']) >= 2


def test_argument_setup_and_loss_scaler(tmp_path):
    entry = ENTRY.replace('def main():', 'def args():\n    return 1\ndef main(n):').replace(
        '    main()', '    n = args()\n    main(n)').replace('model, optimizer', 'model, optimizer, scaler')
    engine = CORE.replace('model, optimizer', 'model, optimizer, loss_scaler').replace(
        'loss.backward()\n        optimizer.step()', 'norm = loss_scaler(loss, optimizer)')
    state = analyze(tmp_path, entry, engine)
    assert state['report']['target_stages'] == ['script:run_pretrain.py']
