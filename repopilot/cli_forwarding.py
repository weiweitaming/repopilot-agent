"""Evidence for directly dispatched CLI calls. Never import the analyzed CLI."""
import ast
import re

from .checkpoint_paths import unique_import
from .device_routes import automatic
from .evidence_agent import writes
from .models import StartupFact
from .parameter_binding import defaults, supplied, transfer_parameter


def target(stmt):
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
        return stmt.targets[0].id


def direct(body):
    for stmt in body:
        if isinstance(stmt, (ast.Return, ast.Raise)):
            break
        if isinstance(stmt, (ast.Assign, ast.Expr)) and isinstance(stmt.value, ast.Call):
            yield stmt, stmt.value


def flag_binding(tree, body, use, attr, args):
    if not isinstance(attr, ast.Attribute) or not isinstance(attr.value, ast.Name):
        return
    namespace = attr.value.id
    prior = body[:body.index(use)]
    if len(writes(prior, namespace)) != 1:
        return
    parses = [(s, c) for s, c in direct(prior) if target(s) == namespace
              and isinstance(c.func, ast.Attribute) and c.func.attr == 'parse_args'
              and isinstance(c.func.value, ast.Name) and not c.args and not c.keywords]
    if len(parses) != 1:
        return
    parse, call = parses[0]
    parser = call.func.value.id
    if len(writes(prior, parser)) != 1:
        return
    setup = prior[:prior.index(parse)]
    constructors = [s for s, c in direct(setup) if target(s) == parser
                    and ast.unparse(c.func) == 'argparse.ArgumentParser'
                    and all(k.arg in {'description', 'add_help', 'prog'} for k in c.keywords)]
    if not constructors or not unique_import(tree, 'argparse', constructors[0].lineno, writes):
        return
    if any(isinstance(n, ast.Name) and n.id == namespace and
           not (isinstance(parent, ast.Attribute) and isinstance(parent.ctx, ast.Load))
           for s in prior[prior.index(parse)+1:] for parent in ast.walk(s) for n in ast.iter_child_nodes(parent)):
        return
    declarations = [(s, c) for s, c in direct(setup) if ast.unparse(c.func) == parser + '.add_argument']
    if sum(isinstance(n, ast.Name) and n.id == parser and isinstance(n.ctx, ast.Load)
           for s in setup for n in ast.walk(s)) != len(declarations):
        return
    matches = []
    for stmt, declaration in declarations:
        if not declaration.args or not isinstance(declaration.args[0], ast.Constant):
            return
        option = declaration.args[0].value
        kw = {k.arg: k.value for k in declaration.keywords}
        if not isinstance(option, str) or 'dest' in kw or None in kw:
            return
        if option.lstrip('-').replace('-', '_') == attr.attr:
            matches.append((stmt, declaration, option, kw))
    if len(matches) != 1:
        return
    stmt, declaration, option, kw = matches[0]
    if (not re.fullmatch(r'--[a-zA-Z][\w-]*', option) or len(declaration.args) != 1
            or set(kw) - {'action', 'help'} or not isinstance(kw.get('action'), ast.Constant)
            or kw['action'].value != 'store_true' or '--' in args
            or any(a.startswith(option + '=') or (a.startswith('--') and a != option and option.startswith(a))
                   for a in args)):
        return
    return option, stmt.lineno, parse.lineno


def routes(tree, stage, args, extractor):
    guards = [s for s in tree.body if isinstance(s, ast.If) and ast.unparse(s.test) == "__name__ == '__main__'"]
    if len(guards) != 1:
        return
    body = guards[0].body
    functions = {s.name: s for s in tree.body if isinstance(s, ast.FunctionDef)
                 and s.lineno < guards[0].lineno}
    ev = extractor.evidence
    for stmt, call in direct(body):
        name = ast.unparse(call.func)
        if name == 'Fire' and not args and len(call.args) == 1 and not call.keywords:
            fn = functions.get(ast.unparse(call.args[0]))
            imports = [s for s in tree.body if isinstance(s, ast.ImportFrom) and not s.level
                       and s.module == 'fire' and s.lineno < stmt.lineno
                       and any(a.name == 'Fire' and not a.asname for a in s.names)]
            if (not fn or len(imports) != 1 or len(writes(tree.body, 'Fire')) != 1
                    or writes(tree.body, fn.name) != [fn] or writes(fn.body, 'device')
                    or not unique_import(tree, 'torch', fn.lineno, writes)):
                continue
            if any(ast.unparse(d) not in {'torch.inference_mode()', 'torch.no_grad()'} for d in fn.decorator_list):
                continue
            default = defaults(fn).get('device')
            if not isinstance(default, ast.IfExp):
                continue
            choice = automatic(default, ev(default.lineno))
            if choice:
                for _, use in direct(fn.body):
                    if transfer_parameter(use) == 'device' or any(
                            k.arg == 'device' and ast.unparse(k.value) == 'device' for k in use.keywords):
                        yield None, StartupFact(kind='automatic_route', value='>'.join(choice.order),
                            evidence=choice.evidence, trace=[ev(imports[0].lineno), ev(stmt.lineno), ev(use.lineno)])
                        break
        fn = functions.get(name)
        if (not fn or fn.decorator_list or writes(tree.body, name) != [fn]
                or sum(isinstance(n, ast.Name) and n.id == name for n in ast.walk(tree)) != 1):
            continue
        for flag, attr in (supplied(fn, call) or {}).items():
            if not isinstance(attr, ast.Attribute) or writes(fn.body, flag):
                continue
            for assign in fn.body:
                dest = target(assign)
                if not dest or not isinstance(assign.value, ast.IfExp):
                    continue
                expr = assign.value
                if (ast.unparse(expr.test) != 'not ' + flag or ast.unparse(expr.body) != "'cuda'"
                        or ast.unparse(expr.orelse) != "'cpu'" or len(writes(fn.body, dest)) != 1):
                    continue
                binding = flag_binding(tree, body, stmt, attr, args)
                if not binding:
                    continue
                option, declared, parsed = binding
                cpu = option in args
                for _, use in direct(fn.body):
                    if use.lineno > assign.lineno and transfer_parameter(use) == dest:
                        yield use, StartupFact(kind='guarded_route' if cpu else 'default_backend',
                            value='cpu' if cpu else 'cuda', cpu_option=option, evidence=ev(expr.lineno),
                            trace=[stage.evidence, ev(declared), ev(parsed), ev(attr.lineno), ev(use.lineno)])
