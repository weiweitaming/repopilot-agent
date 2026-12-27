import pytest
from test_entry_agent import scan

SCRIPT = """import torch
import argparse
backend = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def predict(params):
    net.to(backend)
    image.to(backend)
    net.load_state_dict(torch.load(params.left))
    aux.load_state_dict(torch.load(params.right))
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', required=True)
    parser.add_argument('--unused', default='wrong.pt')
    parser.add_argument('--left', type=str, default='models/left.pt')
    parser.add_argument('--right', default='models/right.pt')
    cli = parser.parse_args()
    predict(cli)
"""
ID="command:README.md:1"


def review(chooser, code=SCRIPT, args="--image cat.png"):
    p=scan(chooser,{"README.md":"python predict.py "+args,"predict.py":code})
    return p,p.startup[ID]


def select(ctx, allowed):
    assert ctx['task']=='explore_bindings'
    for key in ("--right","backend =", "--left"):
        for i,line in ctx["files"].items():
            if key in line:
                return "inspect:"+i
    return "stop"


def test_model_order_and_verified_chain():
    calls=[]
    def choose(ctx, allowed):
        calls.append(ctx)
        return select(ctx,allowed)
    p,facts=review(choose)
    assert len(calls)==3
    assert '--right' not in str(calls[1]['files'])
    assert calls[1]['observations']
    assert [f.value for f in facts if f.kind=='input']==['models/left.pt','models/right.pt']
    assert [f.trace[-1].line_start for f in facts if f.kind=='automatic_route']==[5,6]
    assert not any(f.kind=='unresolved' for f in facts)
    assert any(e.sources[0].line_start==14 for e in p.tool_events if e.action=='核验声明')


@pytest.mark.parametrize("args",["--image=a.jpg --left custom.pt","--image file --left=custom.pt",
                                 "--image file --le x.pt"])
def test_no_default_when_overridden(args):
    _,facts=review(select,args=args)
    assert not any(f.value=="models/left.pt" for f in facts)
    assert any(f.value=="checkpoint source" for f in facts)


@pytest.mark.parametrize('code',[
    SCRIPT.replace('    net.to', '    backend = other()\n    net.to'),
    SCRIPT.replace('def predict','backend = other()\ndef predict'),
])
def test_shadowed_device(code):
    assert not any(f.kind=='automatic_route' for f in review(select,code)[1])


@pytest.mark.parametrize('code',[
    SCRIPT.replace('    predict(cli)', '    cli.left = other\n    predict(cli)'),
    SCRIPT.replace('    net.to','    params.left = other\n    net.to'),
    SCRIPT.replace('    net.to','    update(params)\n    net.to'),
    SCRIPT.replace('    predict(cli)', '    predict(other)'),
    SCRIPT.replace('def predict','@wrapper\ndef predict'),
    SCRIPT.replace('models/left','../left'),
])
def test_do_not_invent_weights(code):
    assert not any(f.value=="models/left.pt" for f in review(select,code)[1])


def test_reject_decoy_and_retry():
    def choose(ctx,allowed):
        for i,line in ctx['files'].items():
            if '--unused' in line:
                return 'inspect:'+i
        return select(ctx,allowed)
    p,facts=review(choose)
    assert any(e.action=='排除声明' for e in p.tool_events)
    assert [f.value for f in facts if f.kind=='input']==['models/left.pt','models/right.pt']


@pytest.mark.parametrize("action",["stop","inspect:999","read:../secret"])
def test_no_tool_no_change(action):
    assert review(lambda *_:action)[1]==review(None)[1]


def test_declaration_budget_is_shared_and_decoys_never_enter_plan():
    code=SCRIPT.replace("backend = torch", "a=0\nb=1\nc=2\nd=3\nbackend = torch")
    choices=[]
    def choose(ctx,allowed):
        choices.append(allowed[0])
        return allowed[0]
    p,facts=review(choose,code)
    assert choices==["inspect:0","inspect:1","inspect:2","inspect:3"]
    assert sum(e.action=="排除声明" for e in p.tool_events)==4
    assert not any(f.kind in ("input","automatic_route") for f in facts)


def test_explicit_weight_does_not_erase_other_default():
    _,facts=review(select,args="--image cat.png --left local.pt")
    assert [f.value for f in facts if f.kind=="input"]==["models/right.pt"]
    assert [f.evidence.line_start for f in facts if f.value=="checkpoint source"]==[7]
