import pytest
from test_entry_agent import scan, analyze_stages, URL, COMMIT
from test_review_paths import pick
from repopilot.master_agent import select_goal

PIPE = """import torch
pipe = Pipeline.from_pretrained(root)
rng = torch.Generator('cuda').manual_seed(3)
im = pipe(x, generator=rng).images[0]
"""
DEMO = """def predict():
    model = load_checkpoint(path)
    with torch.no_grad():
        output = model(x)
if __name__ == '__main__':
    predict()
"""
DOC = "## Inference\npython infer.py\npython predict.py\n"


def review(code=PIPE, doc=DOC, extra=None, choose=pick):
    return scan(choose, {'README.md':doc,'infer.py':code, **(extra or {})}, single_process=True)


def selection(p, **opts):
    return select_goal(dict(repository=p.model_dump(), reproduction_dag=analyze_stages(p).model_dump(),
        notes=[], request=dict(repository_url=URL,ref=COMMIT,goal="inference",single_process=True,**opts)))


def test_choose_existing_with_proof():
    p=review()
    assert selection(p)['target_stages']==['command:README.md:2']
    assert selection(p,target_stage_id='command:README.md:3')['target_stages']==['command:README.md:3']
    assert len(analyze_stages(p).stages)==2
    assert any(e.action=='复核可见入口' and len(e.sources)>=4 for e in p.tool_events)
    assert any(f.kind=='backend' and f.value=='cuda' and f.evidence.line_start==3
               for f in p.startup['command:README.md:2'])


def test_shell_alternative_is_missing():
    p=review(DEMO, '## Inference\nbash run.sh\nbash demo.sh\n')
    assert selection(p)['target_stages']==['script:infer.py']


@pytest.mark.parametrize('opts', [
    {'extra':{'predict.py':PIPE}}, {'choose':None}, {'choose':lambda *_:'stop'},
    {'choose':lambda *_:'select:0'}, {'code':PIPE.replace('im = pipe','pipe = other\nim = pipe')},
    {'code':PIPE.replace('im = pipe','if enabled: im = pipe')},
    {'code':DEMO.replace('output = model(x)','train(model)')},
    {'doc':DOC+'python infer.py --weights b.pt\n'},
    {'doc':DOC+'bash demo.sh\n','extra':{'demo.sh':'echo hi'}},
])
def test_no_automatic_choice(opts):
    p=review(**opts)
    assert not any(e.action=='复核可见入口' for e in p.tool_events)
    assert not any(s.discovery=='model_candidate' for s in analyze_stages(p).stages)


TRAIN = """import torch
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if resume:
        model.to(device)
    else:
        model.to(device)
    while True:
        model.train()
        for data in loader:
            loss.backward()
            optimizer.step()
if __name__ == '__main__':
    main()
"""
TRAIN_DOC = '## Training\npython main.py --model a --lr 1\npython main.py --model a --lr 2\n'


def variants(code=TRAIN,doc=TRAIN_DOC):
    p=scan(pick,{'main.py':code,'README.md':doc},goal='training',single_process=True)
    return p.startup.get('candidate:main.py',[])


def test_only_common_training_evidence():
    facts=variants()
    assert any(f.value=='training variant' for f in facts)
    f,=[f for f in facts if f.kind=='automatic_route']
    assert {5,7}<={e.line_start for e in f.trace}


@pytest.mark.parametrize('code,doc', [
    (TRAIN.replace('loss.backward()', 'pass'),TRAIN_DOC),
    (TRAIN.replace('main()\n','other()\n'),TRAIN_DOC),
    (TRAIN,TRAIN_DOC.replace('--lr 2','--test_only')),
    (TRAIN,TRAIN_DOC.replace('--lr 2','--device cuda')),
    (TRAIN,TRAIN_DOC.replace('--lr 2','--weights other.pt')),
])
def test_no_shared_training(code, doc):
    assert not variants(code,doc)


def test_conditional_transfer_not_common():
    code=TRAIN.replace('else:\n        model.to(device)','else:\n        pass')
    assert not any(f.kind=='automatic_route' for f in variants(code))


@pytest.mark.parametrize('code', [
    PIPE.replace('import torch', 'import fake as torch'),
    PIPE.replace('import torch','import torch\ntorch = shim'),
    PIPE.replace('rng =', 'if enabled: rng ='),
    PIPE.replace("torch.Generator('cuda')","torch.Generator('cpu')"),
])
def test_no_assumed_cuda(code):
    assert not any(f.kind=='backend' and f.value=='cuda' for f in review(code).startup['command:README.md:2'])


def test_template_is_not_a_verified_variant():
    doc=TRAIN_DOC+'python main.py ... --weights EXAMPLE\n'
    f,=[f for f in variants(doc=doc) if f.value=='training variant']
    assert [s.line_start for s in f.trace]==[2,3]


def test_different_models_stay_unselected():
    assert not variants(doc=TRAIN_DOC.replace('a --lr 2','b --lr 2'))


def test_no_train_or_eval_as_bare_inference():
    for option in ('--train','--eval','--mode=train'):
        p=review(doc=DOC.replace('python infer.py','python infer.py '+option))
        assert not p.reviewed_stage_id


def test_unreachable_guard_is_not_proof():
    assert not review(DEMO.replace('    predict()', '    raise RuntimeError()\n    predict()')).reviewed_stage_id
