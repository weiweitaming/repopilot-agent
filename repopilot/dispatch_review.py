"""Bounded investigation of direct parameter and process callback bindings."""
import ast
from http.client import HTTPException

from .checkpoint_paths import default_path, unique_import
from .cli_forwarding import target
from .decision_log import event
from .evidence_agent import writes
from .extract import Extractor
from .models import StartupFact
from .parameter_binding import supplied, transfer_parameter


def direct(body):
    """Stop at possible early exits, never descend into conditional call sites."""
    for stmt in body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if any(isinstance(n, (ast.Return, ast.Raise, ast.Yield, ast.YieldFrom)) for n in ast.walk(stmt)):
            break
        if isinstance(stmt, (ast.Expr, ast.Assign)) and isinstance(stmt.value, ast.Call):
            yield stmt, stmt.value


def shadows(fn, name):
    return any(isinstance(n, ast.arg) and n.arg == name for n in ast.walk(fn.args))


def has_yield(fn):
    pending = list(fn.body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, (ast.Yield, ast.YieldFrom)):
            return True
        pending.extend(ast.iter_child_nodes(node))
    return False


def function(tree, name):
    bound = writes(tree.body, name)
    if len(bound) == 1 and isinstance(bound[0], ast.FunctionDef) and bound[0] in tree.body:
        fn = bound[0]
        if not fn.decorator_list and not has_yield(fn):
            return fn


def resolve(tree, ref, ex, profile, path, links, read):
    if not isinstance(ref, ast.Name):
        return
    name = ref.id
    if sum(isinstance(n, ast.Name) and n.id == name for n in ast.walk(tree)) != 1:
        return
    fn = function(tree, name)
    if fn:
        return tree, fn, ex, []
    bound = writes(tree.body, name)
    if len(bound) != 1:
        return
    for stmt in tree.body:
        if not isinstance(stmt, ast.ImportFrom) or bound[0] not in stmt.names or stmt.lineno >= ref.lineno:
            continue
        link = links.get((path, stmt.lineno, name))
        if not link:
            return
        child, symbol = link
        content = read(child)
        if content:
            module = ast.parse(content)
            fn = function(module, symbol)
            if fn:
                return module, fn, Extractor(profile, child, content), [ex.evidence(stmt.lineno)]


def forwarded(tree, body, stmt, call, fn, origin, trace, ex, gaps):
    params = supplied(fn, call)
    if not params:
        return
    for _, use in direct(fn.body):
        key = transfer_parameter(use)
        source = params.get(key)
        if not isinstance(source, (ast.Name, ast.Attribute)) or writes(fn.body, key):
            continue
        site = origin.evidence(use.lineno)
        if (site.path, site.line_start) not in gaps:
            continue
        via = []
        if isinstance(source, ast.Name):
            prior = body[:body.index(stmt)]
            defs = writes(prior, source.id)
            alias = next((s for s in prior if target(s) == source.id), None)
            if len(defs) != 1 or not alias:
                continue
            via.append(ex.evidence(alias.lineno))
            source = alias.value
        if not isinstance(source, ast.Attribute) or source.attr != 'device':
            continue
        result = default_path(tree, body, stmt, source, writes)
        if not result:
            continue
        value, option, parse = result
        if value not in ('cpu', 'cuda', 'mps') or option.value.args[0].value != '--device':
            continue
        if via and via[0].line_start <= parse.lineno:
            continue
        yield StartupFact(kind='cli_backend' if value == 'cpu' else 'backend', value=value,
                          evidence=ex.evidence(option.lineno),
                          trace=[*trace, ex.evidence(parse.lineno), *via, ex.evidence(call.lineno),
                                 origin.evidence(fn.lineno), site])


def worker(tree, body, stmt, call, module, fn, origin, trace, ex):
    if shadows(fn, 'torch') or len(call.args) not in (2, 3) or not isinstance(call.args[1], ast.Tuple):
        return
    if any(k.arg != 'nprocs' for k in call.keywords) or len(call.args) + len(call.keywords) != 3:
        return
    count = call.args[2] if len(call.args) == 3 else call.keywords[0].value
    if not unique_import(tree, 'torch', stmt.lineno, writes) or not unique_import(module, 'torch', fn.lineno, writes):
        return
    if not (isinstance(count, ast.Constant) and type(count.value) is int and count.value > 0):
        if not isinstance(count, (ast.Name, ast.Attribute)):
            return
        prior = body[:body.index(stmt)]
        stores = [n for s in prior for n in ast.walk(s) if isinstance(n, (ast.Name, ast.Attribute))
                  and not isinstance(n.ctx, ast.Load) and ast.unparse(n) == ast.unparse(count)]
        init = next((s for s in prior if isinstance(s, ast.Assign) and s.targets == stores), None)
        if len(stores) != 1 or not init or ast.unparse(init.value) != 'torch.cuda.device_count()':
            return
        trace = [*trace, ex.evidence(init.lineno)]
    rank = ast.Constant(0)
    bound = supplied(fn, ast.Call(func=call.args[0], args=[rank, *call.args[1].elts], keywords=[]))
    if not bound:
        return
    for _, use in direct(fn.body):
        if ast.unparse(use.func) != 'torch.cuda.set_device' or len(use.args) != 1 or use.keywords:
            continue
        index = use.args[0]
        if isinstance(index, ast.Name) and bound.get(index.id) is rank and not writes(fn.body, index.id):
            yield StartupFact(kind='backend', value='cuda', evidence=origin.evidence(use.lineno),
                              trace=[*trace, ex.evidence(call.lineno), origin.evidence(fn.lineno)])
            return


def candidates(tree, ex, gaps, args):
    guards = [s for s in tree.body if isinstance(s, ast.If) and ast.unparse(s.test) == "__name__ == '__main__'"]
    if len(guards) != 1:
        return
    body = guards[0].body
    for stmt, call in direct(body):
        if not isinstance(call.func, ast.Name):
            continue
        if gaps and not args and any(isinstance(x, (ast.Name, ast.Attribute))
                                     for x in [*call.args, *(k.value for k in call.keywords)]):
            yield 'parameter', body, stmt, call, call.func, []
        fn = function(tree, call.func.id)
        if not fn or fn.lineno >= stmt.lineno or supplied(fn, call) is None:
            continue
        for launch, spawn in direct(fn.body):
            if (ast.unparse(spawn.func) == 'torch.multiprocessing.spawn' and spawn.args
                    and isinstance(spawn.args[0], ast.Name) and not shadows(fn, 'torch')
                    and not shadows(fn, spawn.args[0].id)):
                yield 'spawn', fn.body, launch, spawn, spawn.args[0], [ex.evidence(stmt.lineno)]


def review_calls(profile, stage, facts, read, links, args, choose, remaining):
    if not remaining[0] or not stage.entrypoint.endswith('.py') or any(f.value.endswith(' variant') for f in facts):
        return
    gaps = {(f.evidence.path, f.evidence.line_start) for f in facts if f.value == 'dynamic device'}
    try:
        text = read(stage.entrypoint)
        if not text or (not gaps and 'spawn' not in text):
            return
        tree = ast.parse(text)
        ex = Extractor(profile, stage.entrypoint, text)
        menu = {}
        for mode, body, stmt, call, ref, trace in candidates(tree, ex, gaps, args):
            match = resolve(tree, ref, ex, profile, stage.entrypoint, links, read)
            if not match:
                continue
            module, fn, origin, imports = match
            if module is tree and fn.lineno >= (trace[0].line_start if trace else stmt.lineno):
                continue
            if mode == 'parameter' and not any((origin.path, c.lineno) in gaps
                                                and transfer_parameter(c) for _, c in direct(fn.body)):
                continue
            menu[f'trace:{len(menu)}'] = (mode, body, stmt, call, module, fn, origin, trace + imports)
            if len(menu) == 6:
                break
        while menu and remaining[0]:
            labels = {k:f'{v[0]}: {ast.unparse(v[3])[:200]} -> {v[5].name}' for k,v in menu.items()}
            allowed = [*menu, 'stop']
            remaining[0] -= 1
            action = choose(dict(task='trace_dispatch', goal=stage.kind, files=labels,
                                 allowed=list(allowed)), list(allowed))
            if action == 'stop':
                return
            mode, body, stmt, call, module, fn, origin, trace = menu.pop(action)
            outcome = (worker(tree, body, stmt, call, module, fn, origin, trace, ex) if mode == 'spawn'
                       else forwarded(tree, body, stmt, call, fn, origin, trace, ex, gaps))
            results = list(outcome)
            if not results:
                profile.tool_events.append(event('排除调用链', '参数绑定或设备使用未证实。', ex.evidence(stmt.lineno),
                                                 status='unknown', stage_id=stage.stage_id))
                continue
            for result in results:
                if mode == 'parameter':
                    facts[:] = [f for f in facts if not (f.value == 'dynamic device' and f.evidence == result.trace[-1])]
                else:
                    facts.append(StartupFact(kind='unresolved', value='spawn worker count', evidence=ex.evidence(stmt.lineno)))
                facts.append(result)
                profile.tool_events.append(event('核验调用链', f'{fn.name} 使用 {result.value}。', result.evidence,
                                                 *result.trace, stage_id=stage.stage_id))
    except (OSError, HTTPException, ValueError, TypeError, KeyError, RecursionError, SyntaxError):
        remaining[0] = 0
        profile.tool_events.append(event('调用链待确认', '调用证据不足或工具选择无效。', status='unknown',
                                         stage_id=stage.stage_id))
