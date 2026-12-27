import pytest
from test_entry_agent import create_app, TestClient, start, settled, scan
from test_goal_text import mac

SOURCE = """import argparse
p = argparse.ArgumentParser()
p.add_argument('--point-cloud', required=True)
p.add_argument('--scale', required=False)
args = p.parse_args()
def run():
    process(args.point_cloud)
if __name__ == '__main__':
    run()
"""
OTHER = SOURCE.replace('point-cloud', 'depth-map').replace('point_cloud', 'depth_map')
TEXT = '我有三维点云想做推理'


@pytest.mark.parametrize('opt,choice,expected', [
    (True, 'select:1', True), (True, 'stop', False), (True, 'select:99', False),
    (False, 'select:1', False),
])
def test_input_advice_requires_confirmation(tmp_path, opt, choice, expected):
    calls = []
    def choose(ctx, allowed):
        calls.append(ctx)
        return choice
    def reader(url, ref, **opts):
        return scan(files={'README.md':'## Inference\npython a.py\npython b.py\n',
                           'a.py':OTHER,'b.py':SOURCE}, **opts)
    app = create_app(tmp_path/'db', tmp_path/'profiles', repository_reader=reader,
                     entry_chooser=choose, local_probe=mac)
    with TestClient(app, base_url='http://localhost') as client:
        tid = start(client, goal_text=TEXT, use_intent_model=opt, single_process=True, inspect_local=True)
        prompt, = settled(client, tid)['interrupts']
        a, b = prompt['options']
        assert '--point-cloud' in b['hint'] and 'b.py:3' in b['hint'] and 'b.py:7' in b['hint']
        assert '--depth-map' in a['hint'] and '--scale' not in str(prompt)
        assert b.get('suggested', False) == expected and not a.get('suggested')
        assert (TEXT in str(calls)) == opt
        if opt:
            assert calls[0]['inputs'] == {'select:0':['--depth-map'], 'select:1':['--point-cloud']}
            assert 'files' not in calls[0]
        count = len(calls)
        assert client.post(f'/api/tasks/{tid}/resume', json=dict(interrupt_id=prompt['id'],
            action='select_stage', stage_id=a['stage_id'])).status_code == 202
        assert settled(client, tid)['report']['target_stages'] == [a['stage_id']]
        assert len(calls) == count


@pytest.mark.parametrize('other', [SOURCE, OTHER.replace('    process','    return\n    process'),
    OTHER.replace('    process', '    if False: process'), OTHER.replace('run():', 'run(args=None):'),
    OTHER.replace('    process','    args.depth_map = None\n    process')])
def test_no_semantic_choice_without_distinct_reads(other):
    from test_compare_entries import compare
    def choose(ctx, allowed):
        assert TEXT not in str(ctx)
        return 'select:1'
    p = compare('inference', SOURCE, other, chooser=choose, focus={'text':TEXT})
    assert not p.reviewed_stage_id and not p.suggested_stage_id


def test_method_receiver_before_conditional_reassignment():
    from test_compare_entries import PAIR, compare
    code = PAIR.replace('    process', """    if not args.audio.endswith('.wav'):
        args.audio = 'temp.wav'
    process""")
    p = compare('inference', code, OTHER, focus='face_audio')
    assert p.reviewed_stage_id == 'command:README.md:3'


@pytest.mark.parametrize('text', ['我想试一下推理','只做推理','我不想用点云做推理','点云或者深度图推理'])
def test_generic_or_conflicting_goal_cannot_suggest(text):
    from test_compare_entries import compare
    def choose(ctx, allowed):
        assert ctx['task'] != 'compare_inputs'
        return 'select:0'
    p = compare('inference', SOURCE, OTHER, chooser=choose, focus={'text':text})
    assert not p.suggested_stage_id and not p.reviewed_stage_id
