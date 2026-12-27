"""Recognize bounded, ordered backend choices without executing repository code."""
import ast
from dataclasses import dataclass
import re

from .models import Evidence, StartupFact
from .feasibility_models import FeasibilityCheck

AVAILABILITY = {"torch.cuda.is_available()": "cuda", "torch.backends.mps.is_available()": "mps"}


@dataclass(frozen=True)
class Choice:
    order: tuple[str, ...]
    evidence: Evidence
    explicit: bool = False
    trace: tuple = ()


def literal(node):
    if isinstance(node, ast.Call) and ast.unparse(node.func) == "torch.device" and len(node.args) == 1:
        node = node.args[0]
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value


def automatic(expr, evidence):
    order = []
    while isinstance(expr, ast.IfExp):
        backend = AVAILABILITY.get(ast.unparse(expr.test))
        if not backend or (literal(expr.body) != backend and not (backend == "cuda" and literal(expr.body) == "cuda:0")) or backend in order:
            return None
        order.append(backend)
        expr = expr.orelse
    if order and literal(expr) == "cpu":
        return Choice((*order, "cpu"), evidence)


def forwarded_device(tree, function, call, trace):
    """Require the parsed namespace to reach the device parameter unchanged."""
    defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    target = defs.get(function)
    if not target or not trace or "device" not in [a.arg for a in target.args.args]:
        return False
    if any(isinstance(n, ast.Name) and n.id == "device" and isinstance(n.ctx, ast.Store)
           for stmt in target.body if stmt.lineno < call.lineno for n in ast.walk(stmt)):
        return False
    for owner in defs.values():
        if len(owner.args.args) != 1 or len(owner.body) != 1:
            continue
        arg = owner.args.args[0].arg
        if (owner.body[0].lineno != trace[-1].line_start or
                ast.unparse(owner.body[0]) != f"{function}(**vars({arg}))"):
            continue
        for guard in tree.body:
            if not isinstance(guard, ast.If) or ast.unparse(guard.test) != "__name__ == '__main__'":
                continue
            if len(guard.body) != 2:
                continue
            init, invoke = guard.body
            if not (isinstance(init, ast.Assign) and len(init.targets) == 1
                    and isinstance(init.targets[0], ast.Name) and isinstance(init.value, ast.Call)
                    and ast.unparse(invoke) == f"{owner.name}({init.targets[0].id})"):
                continue
            parser = defs.get(ast.unparse(init.value.func))
            if not parser or not isinstance(parser.body[-1], ast.Return) or parser.body[-1].value is None:
                continue
            returned = parser.body[-1].value
            if isinstance(returned, ast.Name):
                writes = [n for n in ast.walk(parser) if isinstance(n, ast.Name)
                          and n.id == returned.id and isinstance(n.ctx, ast.Store)]
                if len(writes) != 1 or any(isinstance(n, ast.Attribute) and n.attr == "device"
                                            and isinstance(n.ctx, ast.Store) for n in ast.walk(parser)):
                    continue
                returned = next((n.value for n in parser.body if isinstance(n, ast.Assign)
                                 and n.targets == writes), None)
            if not (isinstance(returned, ast.Call) and isinstance(returned.func, ast.Attribute)
                    and returned.func.attr == "parse_args" and not returned.args and not returned.keywords):
                continue
            obj = ast.unparse(returned.func.value)
            options = [n for n in ast.walk(parser) if isinstance(n, ast.Call) and n.args
                       and ast.unparse(n.func) == obj + ".add_argument" and literal(n.args[0]) == "--device"]
            return len(options) == 1 and options[0].lineno < returned.lineno and all(
                kw.arg in {"default", "help"} for kw in options[0].keywords)
    return False


def cuda_assertion(prefix, param, flags):
    """Only a mandatory availability assertion on the non-CPU, non-MPS path counts."""
    normalize = f"str({param}).strip().lower().replace('cuda:', '').replace('none', '')"
    if len(set(flags.values())) != 2:
        return None
    for flag in flags.values():
        writes = [n for stmt in prefix for n in ast.walk(stmt)
                  if isinstance(n, ast.Name) and n.id == flag and isinstance(n.ctx, ast.Store)]
        if len(writes) != 1:
            return None
    for stmt in prefix:
        if isinstance(stmt, ast.Assign) and ast.unparse(stmt) == f"{param} = {normalize}":
            continue
        if any(isinstance(n, (ast.Return, ast.Raise)) or
               (isinstance(n, ast.Name) and n.id == param and isinstance(n.ctx, ast.Store))
               for n in ast.walk(stmt)):
            return None
    guard = prefix[-1]
    if not (isinstance(guard, ast.If) and ast.unparse(guard.test) == f"{flags['cpu']} or {flags['mps']}"
            and len(guard.orelse) == 1 and isinstance(guard.orelse[0], ast.If)):
        return None
    branch = guard.orelse[0]
    if ast.unparse(branch.test) != param:
        return None
    for stmt in branch.body:
        if isinstance(stmt, ast.Assert):
            test = stmt.test
            if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
                test = test.values[0]
            if ast.unparse(test) == "torch.cuda.is_available()":
                return stmt


def explicit_selector(function, extractor, requested, callsite, *, forwarded=False):
    """Follow a parameter equality guard, ordered availability branches and returned device."""
    if not function.args.args or requested[0] not in {"", "cpu", "mps", "0"}:
        return None
    param = function.args.args[0].arg
    flags = {}
    for index, node in enumerate(function.body):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            for name in ("mps", "cpu"):
                if ast.unparse(node.value) == f"{param} == '{name}'":
                    flags[name] = node.targets[0].id
        if not (isinstance(node, ast.If) and len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If)
                and set(flags) == {"cpu", "mps"}):
            continue
        second = node.orelse[0]
        if not (isinstance(node.test, ast.BoolOp) and isinstance(node.test.op, ast.And)
                and [ast.unparse(term) for term in node.test.values] ==
                [f"not {flags['cpu']}", f"not {flags['mps']}", "torch.cuda.is_available()"]):
            continue
        condition = ast.unparse(second.test)
        version_guard = (requested[0] != "mps" and isinstance(second.test, ast.BoolOp)
                         and isinstance(second.test.op, ast.And) and len(second.test.values) == 3
                         and ast.unparse(second.test.values[0]) == flags["mps"]
                         and ast.unparse(second.test.values[1]).startswith("check_version(torch.__version__, ")
                         and ast.unparse(second.test.values[2]) == "torch.backends.mps.is_available()")
        legacy_guard = (requested[0] != "mps" and condition ==
                        f"{flags['mps']} and getattr(torch, 'has_mps', False) and torch.backends.mps.is_available()")
        if (legacy_guard or requested[0] == "0") and not forwarded:
            continue
        if not version_guard and not legacy_guard and condition not in (f"{flags['mps']} and torch.backends.mps.is_available()",
                             f"{flags['mps']} and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()"):
            continue
        if not second.orelse:
            continue
        assignments = [node.body[-1], second.body[-1], second.orelse[-1]]
        if not all(isinstance(a, ast.Assign) and len(a.targets) == 1 and isinstance(a.targets[0], ast.Name)
                   for a in assignments):
            continue
        var = assignments[0].targets[0].id
        if (any(a.targets[0].id != var for a in assignments) or literal(assignments[0].value) not in {"cuda", "cuda:0"}
                or [literal(a.value) for a in assignments[1:]] != ["mps", "cpu"]):
            continue
        tail = function.body[index + 1:]
        if not tail or not isinstance(tail[-1], ast.Return) or ast.unparse(tail[-1]) != f"return torch.device({var})":
            continue
        if any(isinstance(n, ast.Name) and n.id == var and isinstance(n.ctx, ast.Store)
               for stmt in tail for n in ast.walk(stmt)):
            continue
        if requested[0] == "0":
            assertion = cuda_assertion(function.body[:index], param, flags)
            if assertion:
                return Choice(("cuda",), extractor.evidence(assertion.lineno), True,
                              (requested[1], callsite, extractor.evidence(tail[-1].lineno)))
            return None
        order = {"": ("cuda", "cpu"), "mps": ("mps", "cpu"), "cpu": ("cpu",)}[requested[0]]
        return Choice(order, extractor.evidence(second.lineno, second.end_lineno), True,
                      (requested[1], callsite, extractor.evidence(tail[-1].lineno)))


def documents_cpu(call):
    options = {k.arg: k.value for k in call.keywords}
    choices = options.get("choices")
    if choices is not None:
        return isinstance(choices, (ast.List, ast.Tuple)) and any(literal(x) == "cpu" for x in choices.elts)
    return bool(re.search(r"\bcuda or cpu\b|\bcpu or cuda\b", literal(options.get("help")) or "", re.I))


def route_check(fact: StartupFact, device):
    if fact.kind == "guarded_route":
        cli = fact.value == "cpu"
        cpu = cli or device.cuda is False
        return FeasibilityCheck(
            category="software", field="device_route", required=True, bypass="repository_branch",
            evidence=fact.evidence, trace=fact.trace, route_mode="explicit" if cli else "automatic",
            selected_backend="cpu" if cpu else None, status="met" if cpu else "unknown",
            device_evidence=(fact.cpu_option or "--device cpu") if cli else f"cuda={device.cuda}",
            detail=("设备参数选择 CPU，未进入 GPU 分支。" if cli else
                    "CUDA 不可用，模型和样本均跳过 CUDA 转移，按 CPU 路径评估。" if cpu else
                    "CUDA 转移还受配置条件控制，实际后端待确认。"),
            known_issue="仅核对设备分支，未验证模型初始位置、算子或权重。")
    order = fact.value.split(">")
    if fact.kind == "explicit_route" and order == ["cuda"]:
        return FeasibilityCheck(
            category="software", field="cuda", route_mode="explicit", required=True,
            evidence=fact.evidence, trace=fact.trace, bypass="repository_branch",
            status={True: "met", False: "unmet", None: "unknown"}[device.cuda],
            detail="--device 0 触发 CUDA 可用性断言。仓库另有 --device cpu 分支，需单独验证。",
            device_evidence=device.evidence.get("cuda", f"cuda={device.cuda}"),
            cost="CPU 分支需重新评估耗时和内存", known_issue="未验证 GPU 编号、数量、权重和执行结果")
    selected = None
    for name in order:
        available = True if name == "cpu" else getattr(device, name, None) if name in {"cuda", "mps"} else None
        if available is None:
            break
        if available:
            selected = name
            break
    explicit = fact.kind == "explicit_route"
    prefix = "仓库按 --device 参数选择设备，--device mps 分支还需满足仓库的可用性检查。" if explicit else "仓库按可用性自动选择设备。"

    return FeasibilityCheck(
        category="software", field="device_route", route_mode="explicit" if explicit else "automatic",
        selected_backend=selected, required=True, evidence=fact.evidence, trace=fact.trace,
        bypass="repository_branch", status="met" if selected else "unknown",
        detail=prefix + "当前顺序为 " + " → ".join(order) + "，" +
               (f"静态推断选用 {selected}。" if selected else "缺少后端可用性证据。"),
        device_evidence=", ".join(f"{k}={getattr(device, k)}" for k in ("cuda", "mps") if k in order),
        known_issue="仅判断设备选择分支，未验证算子、内存、权重或执行结果")
