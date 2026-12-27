import pytest

from repopilot.intent import parse_intent
from test_entry_agent import TestClient, create_app, scan, settled, start
from test_goal_text import mac

PRE = '我想训练一个用掩码重建视频的自监督预训练模型'
SCRIPTS = ['run_mae_pretraining.py', 'run_class_finetuning.py', 'run_distill.py']


def prompt_for(tmp_path, text, names):
    files = {name: "if __name__ == '__main__':\n    main()" for name in names}

    def reader(url, ref, **opts):
        return scan(files=files, **opts)

    app = create_app(tmp_path/'db', tmp_path/'profiles', repository_reader=reader,
                     entry_chooser=lambda *_: 'stop', local_probe=mac)
    with TestClient(app, base_url='http://localhost') as client:
        tid = start(client, goal_text=text, single_process=True, inspect_local=True)
        state = settled(client, tid)
        prompt, = state['interrupts']
        assert prompt['kind'] == 'target_stage'
        return prompt


@pytest.mark.parametrize('text,index', [
    (PRE, 0), ('用预训练权重微调分类模型', 1), ('用知识蒸馏训练学生网络', 2)])
def test_matching_script_is_only_a_suggestion(tmp_path, text, index):
    prompt = prompt_for(tmp_path, text, SCRIPTS)
    assert {o['entrypoint'] for o in prompt['options']} == set(SCRIPTS)
    assert prompt['shortlist'] == ['script:' + SCRIPTS[index]]
    assert prompt['match'] == 'path'


def test_only_wrong_training_stage_needs_confirmation(tmp_path):
    prompt = prompt_for(tmp_path, PRE, SCRIPTS[1:2])
    assert not prompt.get('shortlist')


def test_two_pretraining_paths_not_ranked_by_name(tmp_path):
    prompt = prompt_for(tmp_path, PRE, SCRIPTS + ['other/pre_train.py'])
    assert not prompt.get('shortlist')
    assert len(prompt['options']) == 4


@pytest.mark.parametrize('text,goal', [
    ('我想做视频预训练', 'training'), ('做知识蒸馏', 'training'),
    ('使用预训练模型做视频推理', 'inference'), ('用预训练权重评测', 'evaluation')])
def test_training_actions_vs_existing_weights(text, goal):
    assert parse_intent(text).goal == goal


@pytest.mark.parametrize('text,expected', [
    ('训练一个语言预训练模型', {'预训练'}),
    ('用预训练模型微调', {'微调'}),
    ('使用预训练权重做知识蒸馏', {'蒸馏'}),
    ('预训练后再微调', {'预训练', '微调'}),
])
def test_training_action_is_separate_from_input(text, expected):
    from repopilot.intent import training_subtasks
    assert training_subtasks(text) == expected


def test_pretrained_language_model_is_not_a_second_training_task():
    from repopilot.intent import training_subtasks
    assert training_subtasks('低秩微调预训练语言模型') == {'微调'}
    assert parse_intent('用预训练视觉模型做图片推理').goal == 'inference'
