from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest

from repopilot.build_skill import build
from repopilot.report_summary import summarize_report
from repopilot.static_outcome import classify, assess


def test_decision_equivalence():
    combinations = list(product(('hardware','software','coverage','artifact'),
                                ('met','unmet','unknown'), (True,False,None)))
    for checks in product(combinations, repeat=3):
        if any(k=='hardware' and s=='unmet' for k,s,_ in checks):
            expected = 'hardware_insufficient'
        elif any(s=='unmet' for _,s,_ in checks):
            expected = 'software_missing'
        elif any(s=='unknown' and r is not False for _,s,r in checks):
            expected = 'unknown'
        else:
            expected = 'supported'
        assert classify(checks) == expected
    assert classify([]) == 'unknown'


def evidence(*checks):
    return dict(repository_url='https://github.com/example/test', commit='a'*40,
                device_id='mac', goal='inference', entrypoint='run.py',
                stages=[dict(stage_id='inference',checks=list(checks))])


CUDA = dict(category='software',field='cuda',status='met',detail='backend',path='run.py',
            line=3,device_evidence='mac snapshot')
COVERAGE = dict(category='coverage',field='stage_requirements',status='met',
                detail='reviewed list',path='README.md',line=6)


def test_incomplete_or_conflicting_evidence():
    assert assess(evidence(CUDA))['outcome']=='unknown'
    assert assess(evidence(COVERAGE))['outcome']=='unknown'
    assert assess(evidence(CUDA, COVERAGE))['outcome']=='supported'
    check = dict(CUDA, status='unmet')
    assert assess(evidence(check))['outcome']=='software_missing'
    assert assess(evidence(dict(check,category='hardware')))['outcome']=='hardware_insufficient'
    for invalid in [dict(check,device_id='other'),dict(check,commit='b'*40),
                    dict(check,line=0),dict(check,required=False),dict(check,device_evidence='')]:
        with pytest.raises(ValueError):
            assess(evidence(invalid))
    data = evidence(CUDA, COVERAGE)
    data['stages'].append(dict(stage_id='prepare',checks=[]))
    assert assess(data)['outcome']=='unknown'


def test_isolated_skill(tmp_path):
    folder = build(tmp_path)
    with pytest.raises(FileExistsError):
        build(tmp_path)
    assert (folder/'SKILL.md').is_file() and (folder/'agents/openai.yaml').is_file()
    def run(script, data):
        result = subprocess.run([sys.executable,'-I','-S','-B',str(folder/'scripts'/script)],
                                cwd=tmp_path, text=True, input=json.dumps(data), capture_output=True, check=True)
        return json.loads(result.stdout)
    sample = (folder/'references/evidence.md').read_text().split('```json')[1].split('```')[0]
    result = run('static_outcome.py',json.loads(sample))
    assert result['outcome']=='software_missing'
    assert result['stages']['inference']['checks'] == json.loads(sample)['stages'][0]['checks']
    assert result['startup_validation']==result['target_validation']==result['artifact_load_validation']=='not_run'
    examples = Path(__file__).resolve().parents[1]/'repopilot/examples/static-path.json'
    for report in json.loads(examples.read_text()).values():
        assert run('report_summary.py',report) == summarize_report(report)
