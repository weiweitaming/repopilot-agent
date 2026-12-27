import pytest
from test_entry_agent import scan, analyze_stages

LIB = """import torch
__all__ = ['load']
def load(name, device='cuda' if torch.cuda.is_available() else 'cpu', jit=False):
    if not jit:
        net = build_model(name).to(device)
        return net
"""
DOC = """```python
import vision
model = vision.load("base")
image = model.encode_image(x)
```"""


def pick(context, allowed):
    return next((a for a in allowed if a.startswith(('select:', 'read:'))), 'stop')


def test_documented_library_entry():
    p = scan(pick, {"README.md": DOC, "vision/vision.py": LIB})
    facts = p.startup["candidate:vision/vision.py"]
    route, = [f for f in facts if f.kind == "automatic_route"]
    assert route.value == "cuda>cpu" and route.evidence.line_start == 3
    assert {("vision/vision.py", 5), ("README.md", 3)} <= {(e.path, e.line_start) for e in route.trace}
    assert any(f.kind == "unresolved" for f in facts)


@pytest.mark.parametrize("code,doc", [
    (LIB.replace("__all__", "private"), DOC), (LIB, DOC.replace("vision.load", "other.load")),
    (LIB.replace("if not jit:", "device = other\n    if not jit:"), DOC),
    (LIB.replace("jit=False", "jit=True"), DOC),
])
def test_no_unverified_library_default(code, doc):
    p = scan(pick, {"README.md": doc, "vision/vision.py": code})
    assert not analyze_stages(p).stages


def test_retry_points_to_unread_entry():
    def retry(context, allowed):
        if "read:0" in allowed:
            return "read:0"
        if "select:1" in allowed:
            return "select:1"
        return "read:1" if "1" in context.get("retry_anchors", {}) else "stop"
    p = scan(retry, {"config.py": "x = 0", "main.py": """import torch
if __name__ == '__main__':
    torch.cuda.set_device(0)
    torch.distributed.init_process_group(backend='nccl')
"""}, "training", single_process=True)
    facts = p.startup["candidate:main.py"]
    assert any(f.kind == "backend" and f.value == "cuda" for f in facts)
    assert any(f.kind == "unresolved" and "distributed" in f.value for f in facts)


TRAIN = """import argparse
import torch
def options():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=10)
    opt = parser.parse_args()
    return opt
def step(loader):
    for i, (images, labels) in enumerate(loader):
        images = images.cuda(non_blocking=True)
def main():
    opt = options()
    for epoch in range(1, opt.epochs + 1):
        step(train_loader)
if __name__ == '__main__':
    main()
"""


@pytest.mark.parametrize("args,code,expected", [
    ("", TRAIN, True), ("--epochs 0", TRAIN, False),
    ("", TRAIN.replace("default=10", "default=0"), False),
    ("", TRAIN.replace("images = images", "if gpu: images = images"), False),
    ("", TRAIN.replace("step(train_loader)", "if debug: step(train_loader)"), False),
    ("", TRAIN.replace("return opt", "opt.epochs = n\n    return opt"), False),
])
def test_epoch_guard(args, code, expected):
    p = scan(files={"train.py": code, "README.md": "python train.py " + args}, goal="training")
    facts = p.startup["command:README.md:1"]
    assert any(f.kind == "backend" and f.evidence.line_start == 10 for f in facts) == expected
