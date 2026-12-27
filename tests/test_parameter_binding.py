import pytest
from test_review_paths import LIB, DOC, pick, scan


def routes(code, doc=DOC):
    profile = scan(pick, {"README.md": doc, "vision/vision.py": code})
    return [f for f in profile.startup.get("candidate:vision/vision.py", []) if f.kind == "automatic_route"]


SPLIT = LIB.replace("net = build_model(name).to(device)", "net = build_model(name)\n        net = net.to(device)")


@pytest.mark.parametrize("code", [
    LIB.replace("device", "place"), LIB.replace("jit", "compiled"),
    LIB.replace("not jit", "jit is False"), SPLIT,
    LIB.replace("name, device", "name, *, device").replace("device", "place").replace("jit", "compiled"),
    LIB.replace(".to(device)", ".to(device=device)"),
])
def test_exported_loader(code):
    route, = routes(code)
    assert route.value == "cuda>cpu"
    assert route.trace[-1].line_start == (6 if code == SPLIT else 5)


@pytest.mark.parametrize("arg", ["device='cuda'", "'cuda'", "device=other", "jit=True", "**kwargs"])
def test_documented_override_is_not_default(arg):
    assert not routes(LIB, DOC.replace('"base"', '"base", ' + arg))


@pytest.mark.parametrize("code", [
    SPLIT.replace("net = net.to", "net = other.to"),
    LIB.replace("return net", "return other"),
    LIB.replace("if not jit:", "jit = use_jit()\n    if not jit:"),
    LIB.replace("if not jit:", "if jit:"),
    LIB.replace("if not jit:", "return None\n    if not jit:"),
])
def test_unproven_route(code):
    assert not routes(code)


def helper(signature, args="", change="", preamble="import torch"):
    files = {"README.md": "python infer.py", "infer.py": f"""from factory import make
if __name__ == '__main__':
    net = make({args})
""", "factory.py": f"""{preamble}
def make({signature}):
    {change}
    return net.to(place)
"""}
    return [f for f in scan(files=files).startup["command:README.md:1"] if f.kind == "backend"]


@pytest.mark.parametrize("signature", ["place='cuda'", "*, place='cuda'", "place=torch.device('cuda')",
                                       "place='cuda', /", "label='cpu', *, place='cuda'"])
def test_helper_binding(signature):
    fact, = helper(signature)
    assert fact.value == "cuda" and fact.evidence.line_start == 2
    assert [(e.path, e.line_start) for e in fact.trace] == [("infer.py", 3), ("factory.py", 4)]


@pytest.mark.parametrize("args", ["'cpu'", "place='cpu'", "place=dynamic", "**opts", "*values", "typo='cpu'"])
def test_no_default_on_override(args):
    assert not helper("place='cuda'", args)


def test_no_default_on_uncertain_binding():
    assert not helper("place='cuda'", change="place = override()")
    assert not helper("place=torch.device('cuda')", preamble="import fake as torch")
    assert not helper("required, place='cuda'")
