"""Inspect a selected keyword expansion or evaluation callback without executing it."""
import ast
from http.client import HTTPException
from pathlib import PurePosixPath

from .checkpoint_paths import unique_import
from .decision_log import event
from .dispatch_review import direct, function, shadows
from .cli_forwarding import direct as cli_calls
from .evidence_agent import writes
from .extract import Extractor
from .models import StartupFact
from .parameter_binding import defaults, supplied, transfer_parameter


def options(fn):
    if not fn.decorator_list or ast.unparse(fn.decorator_list[0]) != 'click.command()':
        return
    names = {}
    for dec in fn.decorator_list[1:]:
        if (not isinstance(dec, ast.Call) or ast.unparse(dec.func) != 'click.option'
                or not dec.args or any(k.arg in {None, 'callback', 'cls', 'multiple', 'nargs'} for k in dec.keywords)):
            return
        if not all(isinstance(a, ast.Constant) and isinstance(a.value, str) and '/' not in a.value for a in dec.args):
            return
        dest = [a.value for a in dec.args if not a.value.startswith('-')]
        flags = [a.value[2:].replace('-', '_').lower() for a in dec.args if a.value.startswith('--')]
        if len(dest) > 1 or len(flags) != 1 or 'device' in dest + flags:
            return
        name = (dest or flags)[0]
        if name in names:
            return
        names[name] = dec
    return names


def mapping(tree, expr):
    if not isinstance(expr, ast.Call):
        return False
    name = ast.unparse(expr.func)
    return ((name == 'dict' and not writes(tree.body, 'dict')) or
            (name == 'dnnlib.EasyDict' and unique_import(tree, 'dnnlib', expr.lineno, writes)))


def preset_table(tree, loop, name):
    """Prove the only variable-key assignment copies keys of a fixed mapping."""
    it = loop.iter
    if not (isinstance(it, ast.Call) and not it.args and not it.keywords and isinstance(it.func, ast.Attribute)
            and it.func.attr == 'items' and isinstance(it.func.value, ast.Subscript)
            and isinstance(it.func.value.value, ast.Name) and isinstance(loop.target, ast.Tuple)
            and len(loop.target.elts) == 2 and all(isinstance(n, ast.Name) for n in loop.target.elts)):
        return
    key, val = (a.id for a in loop.target.elts)
    if key == val or name in (key, val) or len(loop.body) != 1 or loop.orelse:
        return
    assign = loop.body[0]
    if isinstance(assign, ast.If):
        if ast.unparse(assign.test) != f'{name}[{key}] is None' or len(assign.body) != 1 or assign.orelse:
            return
        assign = assign.body[0]
    if ast.unparse(assign) != f'{name}[{key}] = {val}':
        return
    table = it.func.value.value.id
    defs = writes(tree.body, table)
    init = next((s for s in tree.body if isinstance(s, ast.Assign) and s.targets == defs), None)
    if len(defs) != 1 or not init or not isinstance(init.value, ast.Dict) or init.lineno >= loop.lineno:
        return
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and n.id == table and n not in (defs[0], it.func.value.value):
            if not any(isinstance(c, ast.Compare) and c.comparators == [n] and isinstance(c.ops[0], ast.NotIn)
                       for c in ast.walk(tree)):
                return
    for key_node, row in zip(init.value.keys, init.value.values):
        if not isinstance(key_node, ast.Constant) or not mapping(tree, row) or row.args:
            return
        if any(k.arg in (None, 'device') for k in row.keywords):
            return
    return init


def closed_keys(tree, prior, name):
    refs = []
    safe = set()
    for stmt in prior:
        if isinstance(stmt, ast.Assign) and ast.unparse(stmt.targets[0]) == name:
            if (len(stmt.targets) != 1 or not mapping(tree, stmt.value) or stmt.value.keywords
                    or len(stmt.value.args) != 1 or ast.unparse(stmt.value.args[0]) != name):
                return
            safe.update([stmt.targets[0], stmt.value.args[0]])
            refs.append(stmt)
        for node in ast.walk(stmt):
            if isinstance(node, ast.For):
                table = preset_table(tree, node, name)
                if table:
                    safe.update(n for n in ast.walk(node.body[0]) if isinstance(n, ast.Name) and n.id == name)
                    refs.extend([table, node])
            if isinstance(node, ast.Attribute) and node.attr not in ('device', '__dict__'):
                if isinstance(node.ctx, ast.Load) and not node.attr.startswith('_'):
                    safe.add(node.value)
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                dest = node.targets[0]
                if isinstance(dest, ast.Attribute) and not dest.attr.startswith('_') and dest.attr != 'device':
                    safe.add(dest.value)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and ast.unparse(node.func.value)==name:
                return
    if any(isinstance(n, ast.Name) and n.id == name and n not in safe for s in prior for n in ast.walk(s)):
        return
    return refs


def string_net(fn, prior, param, keys):
    """A successful CLI path requires a string before entering the typed branch."""
    dec = keys.get(param)
    if not dec or any(k.arg in ('is_flag','flag_value','count') for k in dec.keywords):
        return False
    if not any(k.arg == 'type' and ast.unparse(k.value) == 'str' for k in dec.keywords):
        return False
    if any(k.arg == 'default' and ast.unparse(k.value) != 'None' for k in dec.keywords):
        return False
    if not any(isinstance(s, ast.If) and ast.unparse(s.test) == f'{fn.args.kwarg.arg}.{param} is None'
               and isinstance(s.body[0], ast.Raise) for s in prior):
        return False
    return True


def expanded(tree, cli, guard, stmt, call, ex):
    keys = options(cli)
    if keys is None or not cli.args.kwarg or not unique_import(tree, 'click', cli.lineno, writes):
        return
    name = cli.args.kwarg.arg
    if (call.args or len(call.keywords) != 1 or call.keywords[0].arg is not None
            or ast.unparse(call.keywords[0].value) != name or not isinstance(call.func, ast.Name)):
        return
    fn = function(tree, call.func.id)
    if not fn or shadows(cli, fn.name) or writes(cli.body, fn.name) or writes(fn.body, 'device'):
        return
    default = defaults(fn).get('device')
    if not (isinstance(default, ast.Call) and ast.unparse(default) == "torch.device('cuda')"
            and unique_import(tree, 'torch', fn.lineno, writes) and fn.lineno < guard.lineno):
        return
    prior = cli.body[:cli.body.index(stmt)]
    if any(isinstance(n, ast.Return) for s in prior for n in ast.walk(s)):
        return
    refs = closed_keys(tree, prior, name)
    if refs is None:
        return
    if any(isinstance(n, ast.arg) and n.arg in ('dnnlib', 'dict') for n in ast.walk(cli.args)):
        return
    if any(writes(prior, n) for n in ('dnnlib','dict')):
        return
    trace = [guard, guard.body[0], cli, *refs, stmt]
    for i, s in enumerate(fn.body):
        if any(isinstance(n, ast.Return) for n in ast.walk(s)) or isinstance(s, ast.Raise):
            break
        body = [s]
        branch = []
        if isinstance(s, ast.If) and isinstance(s.test, ast.Call):
            test = s.test
            if not (ast.unparse(test.func) == 'isinstance' and len(test.args)==2
                    and isinstance(test.args[0], ast.Name) and ast.unparse(test.args[1])=='str'):
                continue
            param = test.args[0].id
            if (param not in {a.arg for a in fn.args.args + fn.args.kwonlyargs}
                    or writes(fn.body[:i], param) or writes(tree.body, 'str') or writes(tree.body, 'isinstance')
                    or not string_net(cli, prior, param, keys)):
                continue
            if any(k.arg == param and not isinstance(k.value, ast.JoinedStr)
                   and not (isinstance(k.value, ast.Constant) and isinstance(k.value.value,str))
                   for r in refs if isinstance(r, ast.Assign) and isinstance(r.value, ast.Dict)
                   for row in r.value.values for k in row.keywords):
                continue
            if any(isinstance(n, ast.Attribute) and n.attr==param and not isinstance(n.ctx,ast.Load)
                   for p in prior for n in ast.walk(p)):
                continue
            body = s.body
            branch = [keys[param], s]
        for _, use in direct(body):
            if transfer_parameter(use) == 'device':
                return StartupFact(kind='backend', value='cuda', evidence=ex.evidence(default.lineno),
                                   trace=[ex.evidence(n.lineno) for n in [*trace, *branch, use]])


def callback(tree, fn, branch, call, ref, stage, sources, read, profile, ex):
    if not isinstance(ref.value, ast.Name):
        return
    alias = ref.value.id
    if shadows(fn, alias) or writes(fn.body, alias) or len(writes(tree.body, alias)) != 1:
        return
    imports = [(s, a) for s in tree.body if isinstance(s, ast.Import) for a in s.names
               if (a.asname or a.name) == alias and s.lineno < fn.lineno]
    if len(imports) != 1:
        return
    imp, symbol = imports[0]
    module = symbol.name.replace('.', '/')
    roots = {PurePosixPath('.'), PurePosixPath(stage.entrypoint).parent, PurePosixPath('src')}
    paths = {str(root / (module + suffix)) for root in roots for suffix in ('.py','/__init__.py')} & set(sources)
    if len(paths)!=1:
        return
    path = paths.pop()
    text = read(path)
    if not text:
        return
    child = ast.parse(text)
    target = function(child, ref.attr)
    if not target or supplied(target, ast.Call(func=ref, args=[], keywords=[])) != {}:
        return
    origin = Extractor(profile, path, text)
    for _, invoke in direct(target.body):
        if not isinstance(invoke.func, ast.Name):
            continue
        setup = function(child, invoke.func.id)
        if not setup or supplied(setup, invoke) is None or writes(target.body, setup.name):
            continue
        if not unique_import(child, 'torch', setup.lineno, writes) or shadows(setup,'torch'):
            continue
        for stmt in setup.body:
            if isinstance(stmt, (ast.Return, ast.Raise)):
                break
            if isinstance(stmt, (ast.Assign, ast.Expr)) and ast.unparse(stmt.value)=='torch.cuda.current_device()':
                return StartupFact(kind='unresolved', value='conditional CUDA callback',
                    evidence=origin.evidence(stmt.lineno),
                    trace=[ex.evidence(n.lineno) for n in (imp, branch, call)] +
                          [origin.evidence(n.lineno) for n in (target, invoke, setup)])


def proposals(tree, stage):
    guards = [s for s in tree.body if isinstance(s,ast.If) and ast.unparse(s.test)=="__name__ == '__main__'"]
    if len(guards) != 1 or len(guards[0].body) != 1:
        return
    guard = guards[0]
    for _, invoke in direct(guard.body):
        if not isinstance(invoke.func,ast.Name) or invoke.args or invoke.keywords:
            continue
        defs = writes(tree.body, invoke.func.id)
        if len(defs)!=1 or defs[0] not in tree.body or not isinstance(defs[0],ast.FunctionDef):
            continue
        fn = defs[0]
        if fn.lineno >= guard.lineno:
            continue
        if fn.args.kwarg and fn.decorator_list:
            for stmt, call in cli_calls(fn.body):
                if any(k.arg is None for k in call.keywords):
                    yield 'expand', fn, stmt, call, guard
        if stage.kind != 'evaluation' or fn.decorator_list or supplied(fn, invoke) is None:
            continue
        for stmt in fn.body:
            if isinstance(stmt, (ast.Return,ast.Raise)):
                break
            while isinstance(stmt, ast.If):
                test = stmt.test
                if (isinstance(test, ast.Compare) and len(test.ops)==1 and isinstance(test.ops[0], ast.Eq)
                        and isinstance(test.comparators[0], ast.Constant)
                        and test.comparators[0].value in ('test','eval','evaluate','evaluation')):
                    for _, call in direct(stmt.body):
                        for kw in call.keywords:
                            if kw.arg in ('fun','fn','callback','target') and isinstance(kw.value,ast.Attribute):
                                yield 'callback', fn, stmt, call, kw.value
                stmt = stmt.orelse[0] if len(stmt.orelse)==1 else None


def review_options(profile, stage, facts, read, sources, choose, remaining):
    if not remaining[0] or not stage.entrypoint.endswith('.py') or any(f.value.endswith(' variant') for f in facts):
        return
    try:
        text = read(stage.entrypoint)
        if not text or ('**' not in text and stage.kind != 'evaluation'):
            return
        tree = ast.parse(text)
        ex = Extractor(profile, stage.entrypoint, text)
        menu = {}
        for proposal in proposals(tree, stage):
            menu[f'trace:{len(menu)}'] = proposal
            if len(menu)==4:
                break
        while menu and remaining[0]:
            labels = {k:f'{v[0]}: {ast.unparse(v[3])[:180]}' for k,v in menu.items()}
            allowed = [*menu, 'stop']
            remaining[0] -= 1
            action = choose(dict(task='trace_options', goal=stage.kind, files=labels, allowed=list(allowed)), list(allowed))
            if action == 'stop':
                return
            mode, fn, stmt, call, ref = menu.pop(action)
            result = (expanded(tree, fn, ref, stmt, call, ex) if mode == 'expand'
                      else callback(tree, fn, stmt, call, ref, stage, sources, read, profile, ex))
            if not result:
                profile.tool_events.append(event('调用参数待确认','未证明参数来源或回调路径。',ex.evidence(call.lineno),
                                                 status='unknown',stage_id=stage.stage_id))
                continue
            facts.append(result)
            uncertain = result.kind == 'unresolved'
            detail = ('评测分支传入的回调包含 CUDA 调用，调度器是否执行它仍待确认。' if uncertain else
                      '按静态映射键检查，命令行与预设均未覆盖 CUDA 默认值。')
            profile.tool_events.append(event('复核调用参数',detail,result.evidence,*result.trace,
                                             stage_id=stage.stage_id,status='unknown' if uncertain else 'observed'))
    except (OSError, HTTPException, ValueError, TypeError, KeyError, RecursionError, SyntaxError):
        remaining[0] = 0
        profile.tool_events.append(event('调用参数待确认','工具选择无效或源码不可解析。',status='unknown',
                                         stage_id=stage.stage_id))
