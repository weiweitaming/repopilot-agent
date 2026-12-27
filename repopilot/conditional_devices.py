"""Bounded evidence for guarded CUDA calls in reachable entry functions."""
import ast

from .device_routes import literal


def common_return(node):
    """Both terminal branches call the same function with the same configuration."""
    calls = []
    for branch in (node.body, node.orelse):
        if not branch:
            return
        last = branch[-1]
        if isinstance(last, ast.With):
            last = last.body[-1]
        if not isinstance(last, ast.Return) or not isinstance(last.value, ast.Call):
            return
        call = last.value
        if not isinstance(call.func, ast.Name) or not call.args or not isinstance(call.args[0], ast.Name):
            return
        calls.append(call)
    a, b = calls
    if a.func.id == b.func.id and a.args[0].id == b.args[0].id:
        return a.func.id, (a.lineno, b.lineno)


def guarded_transfer(body):
    """A CUDA availability flag gates both model and sample transfers."""
    for stmt in body:
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)):
            continue
        flag = stmt.targets[0].id
        expr = stmt.value
        if not (isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.And)
                and ast.unparse(expr.values[0]) == 'torch.cuda.is_available()'):
            continue
        nodes = [n for s in body for n in ast.walk(s)]
        if sum(isinstance(n, ast.Name) and n.id == flag and isinstance(n.ctx, ast.Store)
               for n in nodes) != 1:
            continue
        model = sample = None
        for loop in body:
            if not isinstance(loop, ast.For) or loop.lineno <= stmt.lineno:
                continue
            for item in loop.body:
                if isinstance(item, ast.If) and not item.orelse:
                    test = item.test
                    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
                        test = test.values[0]
                    if (ast.unparse(test) == flag and isinstance(loop.target, ast.Name)
                            and ast.unparse(item.body[0]) == loop.target.id + '.cuda()'):
                        model = item.body[0].lineno
                if isinstance(item, ast.Assign) and isinstance(item.value, ast.IfExp):
                    choice = item.value
                    call = choice.body
                    if (ast.unparse(choice.test) == flag and isinstance(choice.orelse, ast.Name)
                            and isinstance(call, ast.Call) and len(call.args) == 1
                            and ast.unparse(call.func).split('.')[-1] == 'move_to_cuda'
                            and ast.unparse(call.args[0]) == choice.orelse.id
                            and len(item.targets) == 1 and ast.unparse(item.targets[0]) == choice.orelse.id):
                        sample = item.lineno
        if model and sample:
            return stmt.lineno, (model, sample)


def parser_options(tree, fn, call_line, namespace):
    """Bind factory().parse_args() to the actual positional argument at the call."""
    params = [p.arg for p in fn.args.args]
    if namespace not in params:
        return {}
    index = params.index(namespace)
    for guard in tree.body:
        if not isinstance(guard, ast.If) or ast.unparse(guard.test) != "__name__ == '__main__'":
            continue
        last = guard.body[-1]
        if not (last.lineno == call_line and isinstance(last, ast.Expr) and isinstance(last.value, ast.Call)
                and ast.unparse(last.value.func) == fn.name and len(last.value.args) > index
                and isinstance(last.value.args[index], ast.Name)):
            continue
        actual = last.value.args[index].id
        init = guard.body[0]
        if not (isinstance(init, ast.Assign) and len(init.targets) == 1 and ast.unparse(init.targets[0]) == actual
                and isinstance(init.value, ast.Call) and isinstance(init.value.func, ast.Attribute)
                and init.value.func.attr == "parse_args" and not init.value.args and not init.value.keywords):
            continue
        if any(isinstance(n, (ast.Name, ast.Attribute)) and isinstance(n.ctx, ast.Store)
               and ast.unparse(n) in (actual, actual + '.device')
               for s in guard.body[1:] for n in ast.walk(s)):
            continue
        factory = next((f for f in tree.body if isinstance(f, ast.FunctionDef)
                        and ast.unparse(init.value.func.value) == f.name + '()'), None)
        if not factory or not isinstance(factory.body[-1], ast.Return) or not isinstance(factory.body[-1].value, ast.Name):
            continue
        parser = factory.body[-1].value.id
        options = {}
        for s in factory.body:
            if not isinstance(s, ast.Expr) or not isinstance(s.value, ast.Call):
                continue
            c = s.value
            if ast.unparse(c.func) == parser + '.add_argument' and len(c.args) == 1:
                options[literal(c.args[0])] = c
        return options
    return {}


def cli_guard(tree, fn, line, args, requested):
    for i, branch in enumerate(fn.body):
        if not isinstance(branch, ast.If) or branch.orelse or not isinstance(branch.test, ast.Compare):
            continue
        attr = branch.test.left
        if not isinstance(attr, ast.Attribute) or not isinstance(attr.value, ast.Name):
            continue
        ns = attr.value.id
        if ast.unparse(branch.test) != f"{ns}.device == 'gpu'":
            continue
        first = branch.body[0]
        if not (isinstance(first, ast.Expr) and isinstance(first.value, ast.Call)
                and ast.unparse(first.value.func).endswith('.cuda')):
            continue
        options = parser_options(tree, fn, line, ns)
        option = options.get('--device')
        if not option or any(k.arg not in ('help', 'default', 'type') or
                             (k.arg == 'type' and ast.unparse(k.value) != 'str') for k in option.keywords):
            return
        default = next((k.value for k in option.keywords if k.arg == 'default'), None)
        value = requested[0] if requested else literal(default)
        if value not in ('cpu', 'gpu') or '--' in args:
            return
        lines = [option.lineno]
        for prior in fn.body[:i]:
            writes = [n for n in ast.walk(prior) if isinstance(n, (ast.Attribute, ast.Name))
                      and isinstance(n.ctx, ast.Store) and ast.unparse(n) in (ns, ns + '.device')]
            if not writes:
                continue
            if not (isinstance(prior, ast.If) and isinstance(prior.test, ast.Attribute)
                    and ast.unparse(prior.test.value) == ns and not prior.orelse
                    and len(prior.body) == 1 and ast.unparse(prior.body[0]) == f"{ns}.device = 'gpu'"):
                return
            flag = prior.test.attr
            switch = '--' + flag.replace('_', '-')
            decl = options.get(switch)
            if not decl:
                return
            kws = {k.arg: k.value for k in decl.keywords}
            if (literal(kws.get('action')) != 'store_true' or
                    ('dest' in kws and literal(kws['dest']) != flag) or
                    ('default' in kws and ast.unparse(kws['default']) != 'False')):
                return
            lines.extend([decl.lineno, prior.lineno])
            if switch in args:
                value = 'gpu'
                lines.append(prior.body[0].lineno)
        return value, branch.lineno, first.lineno, lines


def same_transfer(branch):
    """Match an identical .to(name) on both straight-line branch prefixes."""
    from .parameter_binding import transfer_parameter

    def first(body):
        for stmt in body:
            if not isinstance(stmt, (ast.Assign, ast.Expr, ast.Pass)):
                return
            call = getattr(stmt, 'value', None)
            name = transfer_parameter(call)
            if name and isinstance(call.func.value, ast.Name):
                return name, call.func.value.id, call.lineno

    yes, no = first(branch.body), first(branch.orelse)
    if yes and no and yes[:2] == no[:2]:
        name = yes[0]
        if not any(isinstance(n, ast.Name) and n.id == name and not isinstance(n.ctx, ast.Load)
                   for n in ast.walk(branch)):
            return name, yes[2], no[2]
