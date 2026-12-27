import pytest
from test_device_routes import EXPLICIT, HELPER, assess
from test_entry_agent import scan
from repopilot.entry_agent import inspect_script
from repopilot.stage_analyzer import analyze_stages

TOP = """import torch
path = 'models/net.pth'
net = Net()
net.load_state_dict(torch.load(path), strict=True)
net.eval()
net.to('cuda')
"""
CYCLE = """import torch
if __name__ == '__main__':
    opt = Options().parse()
    opt.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = create_model(opt)
    model.test()
    save_images(model.get_current_visuals())
"""
ROOT = """from pathlib import Path
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
def run(weights=ROOT / 'net.pt'):
    model = DetectMultiBackend(weights)
def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', default=ROOT / 'net.pt', type=str)
    opt = parser.parse_args()
    return opt
def main(opt):
    run(**vars(opt))
if __name__ == '__main__':
    opt = parse_opt()
    main(opt)
"""


def choose(ctx, allowed):
    return next((a for a in allowed if a != "stop"), "stop")


def test_top_level():
    assert inspect_script(TOP)[0]
    profile = scan(choose, {"test.py": TOP}, single_process=True)
    assert any(f.kind == "input" and f.value == "models/net.pth" for f in profile.startup['candidate:test.py'])


def test_test_role():
    p = scan(choose, {"README.md":"## Training\npython test.py", "test.py": CYCLE}, single_process=True)
    assert any(s.kind=="training" for s in analyze_stages(p).stages)
    assert any(f.kind=="automatic_route" for f in p.startup["candidate:test.py"])


def test_plain_tests_ignored():
    p = scan(choose, {"README.md":"## Training\npython test.py","test.py":CYCLE.replace("save_images","assert_equal")}, single_process=True)
    assert 'candidate:test.py' not in p.startup


def test_version_guard():
    helper = HELPER.replace('elif metal and', "elif metal and check_version(torch.__version__, '1.12.0') and")
    assert any(c.selected_backend=="cpu" for c in assess(EXPLICIT, helper=helper)[1])
    assert not any(c.selected_backend=="mps" for c in assess(EXPLICIT, "--device mps", helper=helper)[1])


@pytest.mark.parametrize("code,ok", [(ROOT,True),(ROOT.replace('net.pt','../bad.pt'),False),
    (ROOT.replace('ROOT = FILE.parents[0]', 'ROOT = elsewhere()'),False),
    (ROOT.replace('run(**vars(opt))', "run(weights='different.pt')"),False)])
def test_root_default(code,ok):
    p = scan(choose, {"README.md":"python infer.py", "infer.py":code})
    facts = p.startup["command:README.md:1"]
    assert any(f.kind=="input" and f.value=="net.pt" for f in facts) == ok
