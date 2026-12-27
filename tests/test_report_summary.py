from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from repopilot.report_summary import summarize_report
from test_repopilot_app import URL, COMMIT, client_for, profile_with, settled, start


def check(status='unknown', category='coverage', field='stage_requirements', **kwargs):
    return dict(category=category, field=field, status=status, detail='核对必要条件', **kwargs)


def device(name, outcome, checks, skipped=()):
    return dict(device_id=name, outcome=outcome, startup_validation='not_run', target_validation='not_run',
                skipped_stages=list(skipped), stages=[dict(stage_id='test', checks=checks)])


def report(*devices):
    return dict(schema_version='0.5', repository_url=URL, commit=COMMIT, target_stages=['test'],
                artifact_load_validation='not_run', devices=list(devices),
                remaining_dag={'stages':[dict(stage_id='test', entrypoint='eval.py')]})


def test_device_scope_and_ranking():
    source = dict(path='eval.py', line_start=11, url=f'{URL}/blob/{COMMIT}/eval.py#L11')
    r = report(device('local', 'software_missing', [check(), check(category='artifact'),
               check('unmet','software','cuda', evidence=source, observed='False')], ['train']),
               device('remote', 'unknown', [check(), check(category='artifact', field='model.pt')]))
    original = deepcopy(r)
    local, remote = summarize_report(r)['devices']
    assert r == original
    assert local['priority']['evidence'] == source
    assert 'CUDA' in local['next_step'] and local['skipped_stages'] == ['train']
    assert remote['priority']['field'] == 'model.pt'
    assert not remote['skipped_stages'] and remote['priority']['evidence'] is None
    assert '兼容性' in remote['next_step']


def test_optional_route_and_supported_are_not_execution():
    r = report(device('local','supported',[check(required=False), check('met')]))
    d, = summarize_report(r)['devices']
    assert d['priority'] is None and '验证' in d['next_step']
    assert d['startup_validation'] == d['target_validation'] == 'not_run'


def test_no_target_or_device():
    r = report(device('local','unknown',[]))
    r['target_stages'] = []
    assert '选定目标入口' in summarize_report(r)['devices'][0]['next_step']
    assert summarize_report(report())['devices'] == []
    with pytest.raises(ValueError):
        summarize_report(dict(r, schema_version='other'))


def test_hardware_and_requirement_evidence():
    source = dict(path='docs.md',line_start=3,url='https://github.com/example')
    r = report(device('local','hardware_insufficient',[
        check('unmet','software','torch'),
        check('unmet','hardware','ram_bytes', requirements=[dict(evidence=source)])]))
    issue = summarize_report(r)['devices'][0]['priority']
    assert issue['field']=='ram_bytes' and issue['evidence']==source


def test_api_and_isolated_cli_have_same_summary(tmp_path):
    with client_for(tmp_path, lambda *_: profile_with('## Evaluation\npython eval.py')) as client:
        task = settled(client, start(client, inspect_local=True, goal='evaluation'))
        raw = client.get('/api/tasks/'+task['id']+'/report').json()
        assert raw == task['report'] and 'report_summary' not in raw
        assert task['report_summary'] == summarize_report(raw)
        tool = Path(__file__).resolve().parents[1]/'repopilot'/'report_summary.py'
        result = subprocess.run([sys.executable, '-I', '-S', '-B', str(tool)],
                                input=json.dumps(raw), text=True, capture_output=True, check=True, cwd=tmp_path)
        assert json.loads(result.stdout) == task['report_summary']


def test_saved_offline_acceptance_reports():
    examples = Path(__file__).resolve().parents[1]/'repopilot'/'examples'/'static-path.json'
    devices = {k:summarize_report(v)['devices'][0] for k,v in json.loads(examples.read_text()).items()}
    assert devices['cuda']['priority'] is devices['training_pruned']['priority'] is None
    assert devices['mps']['priority']['evidence']['path'] == 'runner.py'
    assert devices['mps']['priority']['evidence']['line_start'] == 10
    assert devices['unknown_weight']['priority']['field'] == 'model.pt'


def test_digest_mismatch_does_not_suggest_reuse():
    r = report(device('local','software_missing',[
        check('unmet','artifact','model.pt',observed='digest_mismatch')]))
    assert '暂停复用' in summarize_report(r)['devices'][0]['next_step']
