"""Model-directed declaration review for an entry calling a local function."""
import ast
from http.client import HTTPException

from .checkpoint_paths import default_path, unique_import
from .decision_log import event
from .device_routes import automatic
from .extract import Extractor
from .models import StartupFact
from .stage_analyzer import repo_path


def entry_call(tree, writes):
    guards = [s for s in tree.body if isinstance(s, ast.If)
              and ast.unparse(s.test) == "__name__ == '__main__'"]
    if len(guards) != 1:
        return
    guard = guards[0]
    site = guard.body[-1]
    if not isinstance(site, ast.Expr) or not isinstance(site.value, ast.Call):
        return
    call = site.value
    if (not isinstance(call.func, ast.Name) or call.keywords or len(call.args) != 1
            or not isinstance(call.args[0], ast.Name)):
        return
    name = call.func.id
    defs = writes(tree.body, name)
    if len(defs) != 1 or not isinstance(defs[0], ast.FunctionDef):
        return
    fn = defs[0]
    if (fn not in tree.body or fn.lineno >= site.lineno or fn.decorator_list or
            len(fn.args.args) != 1 or fn.args.posonlyargs or fn.args.kwonlyargs or
            fn.args.vararg or fn.args.kwarg or
            sum(isinstance(n, ast.Name) and n.id == name for n in ast.walk(tree)) != 1):
        return
    return guard, site, fn


def sink(stmt, kind):
    if not isinstance(stmt, (ast.Expr, ast.Assign)) or not isinstance(stmt.value, ast.Call):
        return
    call = stmt.value
    if kind == "dynamic device":
        if isinstance(call.func, ast.Attribute) and call.func.attr == "to" and call.args:
            return call.args[0]
    if kind == "checkpoint source":
        if isinstance(call.func, ast.Attribute) and call.func.attr == "load_state_dict" and call.args:
            call = call.args[0]
        if isinstance(call, ast.Call) and ast.unparse(call.func) == "torch.load" and call.args:
            return call.args[0]


def verify(tree, guard, site, fn, stmt, expr, selected, args, ex, writes):
    arg = fn.args.args[0].arg
    location = ex.evidence(stmt.lineno, stmt.end_lineno)
    if isinstance(expr, ast.Name):
        if (expr.id == arg or not isinstance(selected, ast.Assign) or not isinstance(selected.targets[0], ast.Name)
                or selected.targets[0].id != expr.id or writes(tree.body, expr.id) != selected.targets or
                selected not in tree.body or selected.lineno >= guard.lineno):
            return
        value = selected.value
        if (isinstance(value, ast.Call) and ast.unparse(value.func) == 'torch.device'
                and len(value.args) == 1 and not value.keywords):
            value = value.args[0]
        evidence = ex.evidence(selected.lineno, selected.end_lineno)
        if isinstance(value, ast.Constant) and value.value in ("cuda", "cuda:0", "mps"):
            if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                   and n.func.id in {"exec", "eval", "globals", "locals", "vars"}
                   for n in ast.walk(tree)):
                return
            return StartupFact(kind="backend", value=value.value.split(":")[0], evidence=evidence,
                               trace=[ex.evidence(site.lineno), location])
        route = automatic(value, evidence)
        if route:
            return StartupFact(kind="automatic_route",value=">".join(route.order),evidence=evidence,
                               trace=[ex.evidence(site.lineno), location])
        return
    if not isinstance(expr, ast.Attribute) or not isinstance(expr.value, ast.Name) or expr.value.id != arg:
        return
    for prior in fn.body[:fn.body.index(stmt)]:
        reads = {n.value for n in ast.walk(prior) if isinstance(n, ast.Attribute)
                 and isinstance(n.ctx, ast.Load) and not n.attr.startswith("__")}
        if any(isinstance(n, ast.Name) and n.id == arg and n not in reads for n in ast.walk(prior)):
            return
    mapped = ast.Attribute(value=site.value.args[0], attr=expr.attr, ctx=ast.Load())
    result = default_path(tree, guard.body, site, mapped, writes)
    if not result:
        return
    path, declaration, parse = result
    if declaration is not selected or not path.isprintable() or not repo_path(path) or path.endswith('/'):
        return
    flag = declaration.value.args[0].value
    # A prefix can be an argparse abbreviation. Never infer the default in that case.
    if any(token.startswith("-") and (not token.startswith("--") or flag.startswith(token.split("=")[0]))
           for token in args):
        return
    return StartupFact(kind="input", value=repo_path(path),
                       evidence=ex.evidence(selected.lineno, selected.end_lineno),
                       trace=[ex.evidence(parse.lineno), ex.evidence(site.lineno), location])


def explore(profile, stage, facts, args, read, choose, remaining, writes):
    gaps = {f.evidence.line_start:i for i,f in enumerate(facts) if f.kind=="unresolved"
            and f.value in ("checkpoint source","dynamic device") and f.evidence.path==stage.entrypoint}
    if not gaps or not remaining[0]:
        return
    source = read(stage.entrypoint)
    if not source:
        return
    try:
        tree = ast.parse(source)
        entry = entry_call(tree, writes)
        if not entry:
            return
        guard, site, fn = entry
        if not unique_import(tree, "torch", fn.lineno, writes) or fn.args.args[0].arg=="torch":
            return
        ex = Extractor(profile, stage.entrypoint, source)
        pending = {}
        for stmt in fn.body:
            i = gaps.get(stmt.lineno)
            if i is None or sum(n.lineno==stmt.lineno for n in fn.body)!=1:
                continue
            expr = sink(stmt, facts[i].value)
            if (facts[i].value=="dynamic device" and isinstance(expr, ast.Name) or
                    facts[i].value=="checkpoint source" and isinstance(expr, ast.Attribute)):
                pending[i] = stmt, expr
        nodes = [n for n in tree.body if isinstance(n, ast.Assign) and len(n.targets)==1
                 and isinstance(n.targets[0],ast.Name)]
        nodes.extend(n for n in guard.body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                     and isinstance(n.value.func, ast.Attribute) and n.value.func.attr=="add_argument")
        menu = {str(i):f"{stage.entrypoint}:{n.lineno} {ast.unparse(n)[:160]}" for i,n in enumerate(nodes[:24])}
        history = []
        while pending and menu and remaining[0]:
            allowed = ["inspect:"+k for k in menu]+["stop"]
            context = dict(task="explore_bindings", goal=stage.kind, files=dict(menu),
                           uses=[facts[i].evidence.text[:160] for i in list(pending)[:8]],
                           observations=list(history), allowed=list(allowed))
            remaining[0] -= 1
            action = choose(context, list(allowed))
            if action not in allowed:
                raise ValueError("Invalid declaration")
            if action=="stop":
                remaining[0]=0
                profile.tool_events.append(event("停止探索","模型未继续选择声明。",status="unknown",stage_id=stage.stage_id))
                return
            key = action.split(":")[1]
            menu.pop(key)
            selected = nodes[int(key)]
            confirmed = []
            for i,(stmt,expr) in list(pending.items()):
                result = verify(tree,guard,site,fn,stmt,expr,selected,args,ex,writes)
                if result:
                    facts[i]=result
                    confirmed.append(result)
                    del pending[i]
            history.append(dict(action=action, confirmed=len(confirmed)))
            ref = ex.evidence(selected.lineno,selected.end_lineno)
            if confirmed:
                profile.tool_events.append(event("核验声明", f"已追溯 {len(confirmed)} 处使用位置。", ref,
                    *(e for f in confirmed for e in f.trace),stage_id=stage.stage_id))
            else:
                profile.tool_events.append(event("排除声明","未证明该声明适用于所选命令和调用位置。",
                                                 ref,status="unknown",stage_id=stage.stage_id))
    except (OSError, HTTPException, ValueError, TypeError, KeyError, RecursionError, SyntaxError):
        profile.tool_events.append(event("声明探索","无法核验候选，保留未解决项。",status="unknown",stage_id=stage.stage_id))
