import pytest
from test_entry_agent import scan, analyze_stages

DEMO = """import torch
import argparse
DEVICE = 'cuda'
def demo(args):
    model = Net(args)
    model.load_state_dict(torch.load(args.model))
    model.to(DEVICE)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', help='checkpoint')
    args = parser.parse_args()
    demo(args)
"""
COMMAND = "python demo.py --model=models/demo.pth --path=frames"


def choose(ctx, allowed):
    if ctx.get("task") == "explore_bindings":
        for k, text in ctx["files"].items():
            if "DEVICE =" in text:
                return "inspect:" + k
        return "stop"
    return next((a for a in allowed if a.startswith(("select:", "read:"))), "stop")


def test_documented_demo():
    p = scan(choose, {"demo.py": DEMO, "README.md": COMMAND}, single_process=True)
    s, = analyze_stages(p).stages
    assert s.command == COMMAND
    assert [(i.path, i.evidence.path) for i in s.inputs] == [("models/demo.pth", "README.md")]
    facts = p.startup[s.stage_id]
    assert any(f.kind == "backend" and f.value == "cuda" and f.evidence.line_start == 3 for f in facts)
    assert any(f.value == "checkpoint source" for f in facts)


@pytest.mark.parametrize("change", ["DEVICE = 'cpu'", "globals()['DEVICE'] = 'cpu'"])
def test_overwritten_global(change):
    code = DEMO.replace("    model = Net(args)", "    " + change + "\n    model = Net(args)")
    p = scan(choose, {"demo.py": code, "README.md": COMMAND}, single_process=True)
    assert not any(f.kind == "backend" and f.value == "cuda" for fs in p.startup.values() for f in fs)


def test_ambiguous_documented_weights():
    p = scan(choose, {"demo.py": DEMO, "README.md": COMMAND + "\n" + COMMAND.replace("demo.pth", "other.pth")}, single_process=True)
    assert not any(s.inputs for s in analyze_stages(p).stages)


def test_nested_document_paths():
    data = {"tools/README.md": "python ./tools/infer.py --weights ckpt.pt", "tools/infer.py": DEMO}
    p = scan(files=data)
    s, = analyze_stages(p).stages
    assert s.entrypoint == "tools/infer.py"
    data["tools/tools/infer.py"] = DEMO
    p = scan(files=data)
    assert not any(s.command for s in analyze_stages(p).stages)
    assert any("ambiguous" in msg for msg in p.warnings)

SHARED = """import argparse
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--net_checkpoint', default='./models/net.pt')
    args = parser.parse_args()
    net = build(ckpt_path=args.net_checkpoint)
if __name__ == '__main__':
    main()
"""


@pytest.mark.parametrize("second", ["net", "other"])
def test_shared_checkpoint(second):
    command = "python ./tools/infer.py --net_checkpoint models/{}.pt --dataset {}"
    files = {"tools/infer.py": SHARED, "tools/README.md": command.format("net", "a") + "\n" + command.format(second, "b")}
    p = scan(choose, files, single_process=True)
    shared = [s for s in analyze_stages(p).stages if s.discovery == "model_candidate"]
    if second == "net":
        s, = shared
        assert not s.command
        assert [i.path for i in s.inputs] == ["models/net.pt"]
        assert any(f.value == "inference variant" for f in p.startup[s.stage_id])
    else:
        assert not shared


@pytest.mark.parametrize("args,change,required", [
    ("cfg='a'", "", True),
    ("cfg='a', device='cpu'", "", False),
    ("'a', 'cpu'", "", False),
    ("**options", "", False),
    ("cfg='a'", "device = select()", False),
])
def test_imported_device_default(args, change, required):
    files = {"README.md": "python infer.py", "infer.py": f"""from factory import build
if __name__ == '__main__':
    net = build({args})
""", "factory.py": f"""def build(cfg,
          device='cuda'):
    {change}
    model = load(cfg)
    model = model.to(device)
    return model
"""}
    p = scan(files=files)
    facts = p.startup["command:README.md:1"]
    cuda = [f for f in facts if f.kind == 'backend' and f.value == 'cuda']
    assert bool(cuda) == required
    if required:
        assert cuda[0].evidence.line_start == 2
        assert {(e.path, e.line_start) for e in cuda[0].trace} >= {('infer.py', 3), ('factory.py', 5)}
