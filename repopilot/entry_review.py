"""Narrow, read-only checks for alternative inference entry shapes."""
import ast
from pathlib import PurePosixPath


def binding(stmt):
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
        return stmt.targets[0].id
    return None


def call_of(stmt):
    if isinstance(stmt, (ast.Assign, ast.Expr)) and isinstance(stmt.value, ast.Call):
        return stmt.value


def review_hint(tree):
    for stmt in tree.body:
        call = call_of(stmt)
        if call and ast.unparse(call.func).endswith('.parse_args'):
            return stmt, "待核对顶层命令行参数与管线调用"
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name.startswith(('create_model', 'build_model')):
            return stmt, f"{stmt.name} · 仅见构造函数，推理调用待确认"


def pipeline(tree):
    parser = parsed = loaded = name = None
    if any(isinstance(n, ast.Call) and ast.unparse(n.func).endswith(
            ('.train', '.fit', '.backward', '.step')) for n in ast.walk(tree)):
        return
    for stmt in tree.body:
        call = call_of(stmt)
        fn = ast.unparse(call.func) if call else ''
        if binding(stmt) and fn == 'argparse.ArgumentParser':
            parser = binding(stmt)
        elif parser and binding(stmt) == parser:
            return
        elif parser and fn == parser + '.parse_args' and not call.args and not call.keywords:
            parsed = stmt.lineno
        elif parsed and binding(stmt) and fn.endswith('.from_pretrained'):
            name, loaded = binding(stmt), stmt.lineno
        elif name:
            if binding(stmt) == name and fn in (name + '.to', name + '.eval'):
                continue
            if any(isinstance(n, ast.Name) and n.id == name and not isinstance(n.ctx, ast.Load)
                   for n in ast.walk(stmt)):
                return
            for item in stmt.body if isinstance(stmt, (ast.For, ast.With)) else [stmt]:
                if not isinstance(item, (ast.Assign, ast.Expr)):
                    continue
                value = item.value
                while isinstance(value, (ast.Attribute, ast.Subscript)):
                    value = value.value
                if isinstance(value, ast.Call) and ast.unparse(value.func) == name:
                    return parsed, loaded, value.lineno


def direct_calls(body, names):
    for stmt in body:
        if any(isinstance(n, ast.Name) and n.id in names and not isinstance(n.ctx, ast.Load)
               for n in ast.walk(stmt)):
            return
        for item in stmt.body if isinstance(stmt, (ast.For, ast.With)) else [stmt]:
            call = call_of(item)
            if call:
                yield call


def dispatch(tree, path, command):
    """Prove a literal argparse -> vars/pop -> local handler map -> submit_run chain."""
    if command.split('-')[0] not in {'generate', 'predict', 'infer'}:
        return
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    mains = [n for n in funcs if n.name == 'main']
    if len(mains) != 1 or not any(isinstance(n, ast.If) and ast.unparse(n.test) == "__name__ == '__main__'"
                                  and any(ast.unparse(s) == 'main()' for s in n.body) for n in tree.body):
        return
    parser = subs = dest = registered = args = kwargs = mode = table = None
    for stmt in mains[0].body:
        key = binding(stmt)
        call = call_of(stmt)
        fn = ast.unparse(call.func) if call else ''
        if key and key in (parser, subs, args, kwargs, mode, table):
            return
        if key and fn == 'argparse.ArgumentParser':
            parser = key
        elif key and parser and fn == parser + '.add_subparsers':
            subs = key
            dest = next((k.value.value for k in call.keywords if k.arg == 'dest'
                         and isinstance(k.value, ast.Constant)), None)
        elif subs and dest and fn == subs + '.add_parser' and call.args and ast.unparse(call.args[0]) == repr(command):
            registered = stmt.lineno
        elif key and registered and fn == parser + '.parse_args':
            args = key
        elif key and args and call and ast.unparse(call) == f'vars({args})':
            kwargs = key
        elif key and kwargs and call and ast.unparse(call) == f'{kwargs}.pop({dest!r})':
            mode = key
        elif key and mode and isinstance(stmt.value, ast.Dict):
            entries = [(k, v) for k, v in zip(stmt.value.keys, stmt.value.values)
                       if isinstance(k, ast.Constant) and k.value == command]
            if len(entries) != 1 or not all(isinstance(k, ast.Constant) for k in stmt.value.keys):
                continue
            label, target = entries[0]
            handlers = [h for h in funcs if isinstance(target, ast.Constant)
                        and target.value == PurePosixPath(path).stem + '.' + h.name]
            if len(handlers) != 1:
                return
            table = key
        elif table and fn.endswith('.submit_run') and len(call.args) >= 2 and ast.unparse(call.args[1]) == f'{table}[{mode}]':
            handler = handlers[0]
            calls = [n for n in ast.walk(handler) if isinstance(n, ast.Call)]
            if any(ast.unparse(c.func).endswith(('.train', '.fit', '.backward')) for c in calls):
                return
            for load in handler.body:
                loader = call_of(load)
                if not isinstance(load, ast.Assign) or not loader or not ast.unparse(loader.func).endswith(('.load_networks', '.from_pretrained')):
                    continue
                names = {n.id for n in ast.walk(load.targets[0]) if isinstance(n, ast.Name)}
                for run in direct_calls(handler.body[handler.body.index(load) + 1:], names):
                    if (run.lineno > load.lineno and isinstance(run.func, ast.Attribute)
                            and run.func.attr in {'run', 'predict', 'generate'} and ast.unparse(run.func.value) in names):
                        return registered, label.lineno, stmt.lineno, handler.lineno, load.lineno, run.lineno


def inference_use(tree):
    """Require a loaded object to be invoked, not merely a suggestive filename."""
    from .evidence_agent import writes
    from .parameter_binding import supplied
    scopes = [(tree.body, ())]
    for guard in tree.body:
        if not isinstance(guard, ast.If) or ast.unparse(guard.test) != "__name__ == '__main__'":
            continue
        for stmt in guard.body:
            if isinstance(stmt, (ast.Return, ast.Raise)):
                break
            call = call_of(stmt)
            if not call or not isinstance(call.func, ast.Name):
                continue
            defs = writes(tree.body, call.func.id)
            if len(defs) != 1 or not isinstance(defs[0], ast.FunctionDef) or defs[0] not in tree.body:
                continue
            fn = defs[0]
            if fn.lineno >= guard.lineno:
                continue
            if fn.decorator_list:
                if (len(fn.decorator_list) != 1 or not isinstance(fn.decorator_list[0], ast.Call)
                        or ast.unparse(fn.decorator_list[0].func) != 'hydra.main'):
                    continue
            elif supplied(fn, call) is None:
                continue
            scopes.append((fn.body, (guard.lineno, call.lineno)))
    for body, prefix in scopes:
        if any(isinstance(n, ast.Call) and ast.unparse(n.func).split('.')[-1]
               in {'train', 'fit', 'backward', 'step'} for s in body for n in ast.walk(s)):
            continue
        proof = loaded_call(body, body)
        if proof:
            return (*prefix, *proof)
        for stmt in body:
            if isinstance(stmt, (ast.Return, ast.Raise)):
                break
            if isinstance(stmt, ast.Try):
                proof = loaded_call(stmt.body, body)
                if proof:
                    return (*prefix, *proof)


def loaded_call(statements, scope):
    from .evidence_agent import writes
    for stmt in statements:
        if isinstance(stmt, (ast.Return, ast.Raise)):
            break
        name, call = binding(stmt), call_of(stmt)
        if not name or not call or ast.unparse(call.func).split('.')[-1] not in {
                'from_pretrained', 'load_checkpoint', 'load_model'}:
            continue
        if writes(scope, name) != stmt.targets:
            continue
        for later in statements[statements.index(stmt)+1:]:
            if isinstance(later, (ast.Return, ast.Raise)):
                break
            if isinstance(later, ast.If):
                continue
            line = prediction(later, name)
            if line:
                return stmt.lineno, line


def prediction(stmt, name, guarded=False):
    if isinstance(stmt, ast.With):
        guarded = guarded or any(ast.unparse(i.context_expr) in ('torch.no_grad()', 'torch.inference_mode()')
                                 for i in stmt.items)
    if isinstance(stmt, (ast.With, ast.For, ast.If)):
        blocks = [stmt.body] if not isinstance(stmt, ast.If) else [stmt.body, stmt.orelse]
        for block in blocks:
            for item in block:
                if isinstance(item, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                    break
                line = prediction(item, name, guarded)
                if line:
                    return line
    if not isinstance(stmt, (ast.Assign, ast.Expr)):
        return
    value = stmt.value
    while isinstance(value, (ast.Attribute, ast.Subscript)):
        value = value.value
    if (isinstance(value, ast.Call) and ast.unparse(value.func) == name
            and (guarded or value is not stmt.value or any(k.arg == 'generator' for k in value.keywords))):
        return value.lineno


def documented_scripts(profile, sources):
    """Match a literal launcher and script. Placeholder arguments are never carried into a plan."""
    import re
    from .stage_analyzer import parse_command, distributed_launcher
    scripts = {}
    for finding in profile.findings:
        if finding.kind != 'command' or finding.scope != 'readme':
            continue
        value = finding.value
        if not re.match(r'^(?:[$>]\s*)?(?:python(?:3(?:\.\d+)?)?\s+)?[\w./-]+\.py(?:\s|$)', value):
            continue
        # Mask identifier slots only for lookup. Never replay the substituted command.
        value = re.sub(r'(?<=\s)\[[A-Za-z_][A-Za-z_0-9]*\](?:_[A-Za-z0-9_]+)?(?=\s|$)', 'PLACEHOLDER', value)
        parsed = parse_command(value)
        if not parsed or distributed_launcher(value):
            continue
        path, args = parsed
        if any(arg in ('--help', '-h') for arg in args):
            continue
        doc = finding.evidence
        matches = {path, (PurePosixPath(doc.path).parent / path).as_posix()}.intersection(sources)
        if len(matches) == 1:
            scripts.setdefault(matches.pop(), doc)
    return scripts


def batch_inference(tree):
    """A documented module can run a forward pass directly, without a main guard."""
    from .evidence_agent import writes
    if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
           and n.func.attr in {'train', 'fit', 'backward', 'step', 'optimize_parameters'}
           for n in ast.walk(tree)):
        return
    constructors, evaluated = {}, {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Raise):
            return
        call = call_of(stmt)
        name = binding(stmt)
        if name and call and isinstance(call.func, (ast.Name, ast.Attribute)):
            constructors[name] = stmt
        if (isinstance(stmt, ast.Expr) and call and not call.args and not call.keywords
                and isinstance(call.func, ast.Attribute) and call.func.attr == 'eval'
                and isinstance(call.func.value, ast.Name) and call.func.value.id in constructors):
            evaluated[call.func.value.id] = stmt
        if not isinstance(stmt, ast.For):
            continue
        for item in stmt.body:
            if isinstance(item, (ast.Break, ast.Continue, ast.Raise)):
                break
            use = call_of(item)
            if not use or not isinstance(use.func, ast.Name) or use.func.id not in evaluated:
                continue
            name = use.func.id
            if (use.args and any(k.arg == 'mode' and isinstance(k.value, ast.Constant)
                                 and k.value.value == 'inference' for k in use.keywords)
                    and writes(tree.body, name) == constructors[name].targets):
                return constructors[name].lineno, evaluated[name].lineno, use.lineno
