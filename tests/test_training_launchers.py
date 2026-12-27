import pytest
from test_entry_agent import scan, analyze_stages
from repopilot.stage_analyzer import parse_command

SOURCE = """def main():
    if cfg.TRAIN.ENABLE:
        launch_job(cfg=cfg, func=train)
if __name__ == '__main__':
    main()
"""
LOOP = """def fit(optimizer):
    loss.backward()
    optimizer.step()
if __name__ == '__main__':
    fit(opt)
"""
LAUNCH = 'python -m torch.distributed.launch --nproc_per_node=1 src/adapt.py --train_data data'
FENCE = '## Training\n```\npython app.py --cfg example.yaml NUM_GPUS 8 ' + chr(92) + '\n```'


def candidates(doc, path, source, extra=None):
    files = {'demo/README.md': doc, 'demo/'+path: source, **(extra or {})}
    profile = scan(files=files, goal='training', single_process=True,
                   focus={'text':'训练视频分类模型'}, chooser=lambda *_: 'stop')
    return [s for s in analyze_stages(profile).stages if s.discovery == 'model_candidate']


def test_launcher_argument_is_the_script():
    assert parse_command(LAUNCH) == ('src/adapt.py', ['--train_data','data'])


@pytest.mark.parametrize('doc,path,source', [(LAUNCH,'src/adapt.py',LOOP),(FENCE,'app.py',SOURCE)])
def test_training_template_keeps_only_candidate(doc,path,source):
    stage, = candidates(doc,path,source)
    assert stage.entrypoint == 'demo/'+path and stage.command is None
    assert stage.kind == 'training'


def test_no_ambiguous_inactive_or_shell_template():
    assert not candidates(LAUNCH,'src/adapt.py',LOOP,{'src/adapt.py':LOOP})
    assert not candidates(FENCE,'app.py',SOURCE.replace('func=train','func=test'))
    assert not candidates(FENCE.replace('8 ', '8 ; echo bad '),'app.py',SOURCE)
    assert not candidates(LAUNCH,'src/adapt.py',LOOP.replace('optimizer.step()', 'pass'))
    assert not candidates(LAUNCH+' --evaluate','src/adapt.py',LOOP)
    assert not candidates(FENCE.replace('NUM_GPUS 8','TRAIN.ENABLE False'),'app.py',SOURCE)
