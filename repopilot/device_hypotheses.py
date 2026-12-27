"""Bounded model choices over source references. Only verified facts enter the plan."""
import ast
from http.client import HTTPException
from pathlib import PurePosixPath

from .checkpoint_paths import unique_import
from .decision_log import event
from .extract import Extractor
from .models import StartupFact
from .parameter_binding import defaults


def transfer(fn, line):
    """Find a simple .to(...) use on the already traced straight-line path."""
    body = list(fn.body)
    while body:
        stmt = body.pop(0)
        if isinstance(stmt, (ast.Return, ast.Raise)) and stmt.lineno < line:
            return
        if isinstance(stmt, ast.With):
            body[:0] = stmt.body
            continue
        if stmt.lineno != line or not isinstance(stmt, (ast.Expr, ast.Assign, ast.Return)):
            continue
        call = stmt.value
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and call.func.attr == "to" and len(call.args) == 1 and not call.keywords):
            return call.args[0]


def verify_default(tree, fn, name, args, writes, ex, use):
    """A Click callback's unexposed parameter keeps its Python default."""
    if (writes(fn.body, name) or writes(tree.body, fn.name) != [fn]
            or not unique_import(tree, "click", fn.lineno, writes)
            or not unique_import(tree, "torch", fn.lineno, writes)):
        return
    guards = [s for s in tree.body if isinstance(s, ast.If)
              and ast.unparse(s.test) == "__name__ == '__main__'"]
    if (len(guards) != 1 or len(guards[0].body) != 1
            or ast.unparse(guards[0].body[0]) != fn.name + "()"
            or guards[0].lineno < fn.lineno):
        return
    if not fn.decorator_list or ast.unparse(fn.decorator_list[0]) != "click.command()":
        return
    options = set()
    for dec in fn.decorator_list[1:]:
        if not (isinstance(dec, ast.Call) and ast.unparse(dec.func) == "click.option" and dec.args):
            return
        if any(k.arg in (None, "callback", "cls") for k in dec.keywords):
            return
        for arg in dec.args:
            if not isinstance(arg, ast.Constant) or not isinstance(arg.value, str):
                return
            if "/" in arg.value or arg.value.lstrip("-").replace("-", "_").lower() == name.lower():
                return
            options.add(arg.value)
    if any(a.startswith("-") and a.partition("=")[0] not in options for a in args):
        return
    default = defaults(fn).get(name)
    if not (isinstance(default, ast.Call) and ast.unparse(default.func) == "torch.device"
            and len(default.args) == 1 and not default.keywords):
        return
    literal = default.args[0]
    if isinstance(literal, ast.Constant) and literal.value in ("cuda", "cuda:0", "mps"):
        return StartupFact(kind="backend", value=literal.value.split(":")[0],
                           evidence=ex.evidence(default.lineno),
                           trace=[ex.evidence(guards[0].body[0].lineno), use])


def returned_device(stmt, alias):
    if not isinstance(stmt, ast.Return):
        return
    value = stmt.value
    if not (isinstance(value, ast.Call) and ast.unparse(value.func) == alias + ".device"
            and len(value.args) == 1 and not value.keywords):
        return
    arg = value.args[0]
    if isinstance(arg, ast.JoinedStr) and len(arg.values) == 1:
        arg = arg.values[0]
    if isinstance(arg, ast.Constant):
        return arg.value


def verify_helper(child, candidate, symbol, writes, ex, link, use):
    if (candidate.name != symbol or writes(child.body, symbol) != [candidate]
            or candidate.decorator_list or ast.unparse(candidate.args)):
        return
    body = candidate.body[1:] if ast.get_docstring(candidate) is not None else candidate.body
    if len(body) != 2 or not isinstance(body[0], ast.If):
        return
    guard, fallback = body
    if guard.orelse or len(guard.body) != 1:
        return
    for stmt in child.body:
        if not isinstance(stmt, ast.Import) or stmt.lineno >= candidate.lineno:
            continue
        for item in stmt.names:
            alias = item.asname or item.name
            if (item.name == "torch" and writes(child.body, alias) == [item]
                    and ast.unparse(guard.test) == alias + ".cuda.is_available()"
                    and returned_device(guard.body[0], alias) == "cuda"
                    and returned_device(fallback, alias) == "cpu"):
                return StartupFact(kind="automatic_route", value="cuda>cpu",
                                   evidence=ex.evidence(guard.lineno),
                                   trace=[link, ex.evidence(guard.body[0].lineno),
                                          ex.evidence(fallback.lineno), use])


def module_source(tree, fn, expr, path, sources, writes):
    if not (isinstance(expr, ast.Call) and not expr.args and not expr.keywords
            and isinstance(expr.func, ast.Attribute) and isinstance(expr.func.value, ast.Name)):
        return
    alias = expr.func.value.id
    bound = writes(tree.body, alias)
    if (len(bound) != 1 or writes(fn.body, alias)
            or any(isinstance(n, ast.arg) and n.arg == alias for n in ast.walk(fn.args))):
        return
    for stmt in tree.body:
        if not (isinstance(stmt, ast.ImportFrom) and not stmt.level and stmt.module and bound[0] in stmt.names):
            continue
        module = stmt.module.replace(".", "/")
        paths = set()
        for root in {PurePosixPath("."), PurePosixPath(path).parent, PurePosixPath("src")}:
            package = root / module
            if str(package) + ".py" in sources or str(package / "__init__.py") in sources:
                return
            target = str(package / (bound[0].name + ".py"))
            if target in sources:
                paths.add(target)
        if len(paths) == 1:
            return paths.pop(), stmt.lineno


def propose(profile, stage, tree, ex, fact, read, sources, args, writes):
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        expr = transfer(fn, fact.evidence.line_start)
        if isinstance(expr, ast.Name) and expr.id in defaults(fn) and fn.decorator_list:
            value = defaults(fn)[expr.id]
            yield (f"default {fn.name}({expr.id}={ast.unparse(value)[:120]})",
                   ex.evidence(value.lineno),
                   lambda: verify_default(tree, fn, expr.id, args, writes, ex, fact.evidence))
            return
        source = module_source(tree, fn, expr, stage.entrypoint, sources, writes)
        if not source:
            continue
        path, line = source
        content = read(path)
        if not content:
            return
        child = ast.parse(content)
        origin = Extractor(profile, path, content)
        for candidate in child.body:
            if isinstance(candidate, ast.FunctionDef) and not ast.unparse(candidate.args):
                yield (f"{path}:{candidate.lineno} def {candidate.name}() for {ast.unparse(expr)}",
                       origin.evidence(candidate.lineno),
                       lambda c=candidate: verify_helper(child, c, expr.func.attr, writes, origin,
                                                         ex.evidence(line), fact.evidence))
        return


def investigate(profile, stage, facts, read, sources, args, choose, remaining, writes):
    gaps = [(i, f) for i, f in enumerate(facts) if f.kind == "unresolved"
            and f.value == "dynamic device" and f.evidence.path == stage.entrypoint]
    if not gaps or not remaining[0]:
        return
    log = profile.tool_events
    try:
        text = read(stage.entrypoint)
        if not text:
            return
        tree = ast.parse(text)
        ex = Extractor(profile, stage.entrypoint, text)
        for index, fact in gaps[:8]:
            if not remaining[0]:
                break
            options = {f"verify:{i}": item for i, item in enumerate(
                propose(profile, stage, tree, ex, fact, read, sources, args, writes)) if i < 8}
            history = []
            while options and remaining[0]:
                allowed = [*options, "stop"]
                context = dict(task="device_hypothesis", goal=stage.kind, use=fact.evidence.text[:200],
                               files={k:v[0] for k,v in options.items()}, observations=list(history),
                               allowed=list(allowed))
                remaining[0] -= 1
                action = choose(context, list(allowed))
                if action == "stop":
                    remaining[0] = 0
                    log.append(event("停止设备核验", "保留未确认的设备选择。", fact.evidence,
                                     status="unknown", stage_id=stage.stage_id))
                    return
                if action not in options:
                    raise ValueError("Invalid hypothesis")
                label, ref, verify = options.pop(action)
                log.append(event("提出设备假设", label, fact.evidence, ref, stage_id=stage.stage_id,
                                 status="unknown"))
                result = verify()
                if result:
                    facts[index] = result
                    log.append(event("核验设备假设", result.value, result.evidence, *result.trace,
                                     stage_id=stage.stage_id))
                    break
                history.append(dict(action=action, reason="Binding or return path not proven. Try a different source."))
                log.append(event("排除设备假设", "无法证明该声明决定此处设备。", ref,
                                 status="unknown", stage_id=stage.stage_id))
    except (OSError, HTTPException, ValueError, TypeError, KeyError, RecursionError, SyntaxError):
        remaining[0] = 0
        log.append(event("设备核验中止", "没有可核验的工具结果，保留未知。", status="unknown",
                         stage_id=stage.stage_id))
