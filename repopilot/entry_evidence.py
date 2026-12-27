"""Static evidence for exported model loaders and training batch transfers."""
import ast
from pathlib import PurePosixPath
import re

from .device_routes import automatic
from .extract import Extractor
from .models import StartupFact
from .parameter_binding import defaults, supplied, transfer_parameter


def false_guard(test):
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        flag = test.operand
    elif (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Is)
          and isinstance(test.comparators[0], ast.Constant) and test.comparators[0].value is False):
        flag = test.left
    else:
        return
    if isinstance(flag, ast.Name):
        return flag.id


def returned_transfer(body):
    """Recognize a constructed model moved inline or in the next assignment."""
    from .evidence_agent import writes
    first = body[0]
    if not (isinstance(first, ast.Assign) and len(first.targets) == 1
            and isinstance(first.targets[0], ast.Name) and isinstance(first.value, ast.Call)):
        return
    model = first.targets[0].id
    use = first
    if not transfer_parameter(first.value) and len(body) > 1:
        use = body[1]
        if not (isinstance(use, ast.Assign) and len(use.targets) == 1 and ast.unparse(use.targets[0]) == model
                and transfer_parameter(use.value) and ast.unparse(use.value.func.value) == model):
            return
    param = transfer_parameter(use.value)
    if not param:
        return
    for stmt in body[body.index(use)+1:]:
        if isinstance(stmt, ast.Return):
            result = stmt.value
            if isinstance(result, ast.Tuple) and result.elts:
                result = result.elts[0]
            if isinstance(result, ast.Name) and result.id == model:
                return param, use
            return
        if writes([stmt], model) or any(isinstance(n, (ast.Return, ast.Raise)) for n in ast.walk(stmt)):
            return


def public_names(tree):
    exports = [s.value for s in tree.body if isinstance(s, ast.Assign)
               and len(s.targets) == 1 and ast.unparse(s.targets[0]) == "__all__"]
    if len(exports) != 1 or not isinstance(exports[0], (ast.List, ast.Tuple)):
        return set()
    return {n.value for n in exports[0].elts if isinstance(n, ast.Constant)}


def library_loader(profile, path, source, read):
    """Match a public loader with a Python example in the project README."""
    from .evidence_agent import writes
    from .checkpoint_paths import unique_import
    tree = ast.parse(source)
    names = public_names(tree)
    ex = Extractor(profile, path, source)
    for fn in tree.body:
        if not (isinstance(fn, ast.FunctionDef) and fn.name in names and not fn.decorator_list
                and unique_import(tree, "torch", fn.lineno, writes) and writes(tree.body, fn.name) == [fn]):
            continue
        values = defaults(fn)
        for branch in fn.body:
            if isinstance(branch, (ast.Return, ast.Raise)):
                break
            if not isinstance(branch, ast.If):
                continue
            flag = false_guard(branch.test)
            default = values.get(flag)
            if not isinstance(default, ast.Constant) or default.value is not False:
                continue
            resets = [n.targets[0] for n in ast.walk(fn) if isinstance(n, ast.Assign)
                      and ast.unparse(n) == f"{flag} = False"]
            if writes(fn.body, flag) != resets:
                continue
            transfer = returned_transfer(branch.body)
            if not transfer:
                continue
            param, use = transfer
            if param not in values or writes(fn.body, param):
                continue
            route = automatic(values[param], ex.evidence(fn.lineno))
            if not route:
                continue
            ref = documented_call(profile, path, fn, param, flag, values[param], read)
            if ref:
                return StartupFact(kind="automatic_route", value=">".join(route.order),
                                   evidence=route.evidence, trace=[ref, ex.evidence(use.lineno)])


def documented_call(profile, path, fn, param, flag, default, read):
    from .evidence_agent import writes
    module = PurePosixPath(path).stem
    for file in profile.files_read:
        if file.path.lower() != "readme.md":
            continue
        doc = read(file.path)
        for block in re.finditer(r"^```python[ \t]*\n(.*?)^```", doc, re.M | re.S):
            try:
                body = ast.parse(block[1]).body
            except (SyntaxError, RecursionError, ValueError):
                continue
            for i, stmt in enumerate(body):
                if not (isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call)
                        and ast.unparse(stmt.value.func) == module + "." + fn.name
                        and any(isinstance(s, ast.Import) and ast.unparse(s) == "import " + module for s in body[:i])):
                    continue
                args = supplied(fn, stmt.value)
                if args is None or flag in args and ast.unparse(args[flag]) != "False":
                    continue
                if param in args:
                    expr = args[param]
                    if isinstance(expr, ast.Name):
                        bound = writes(body[:i], expr.id)
                        expr = next((n.value for n in body[:i] if isinstance(n, ast.Assign)
                                     and len(bound) == 1 and n.targets == bound), None)
                    if expr is None or ast.dump(expr) != ast.dump(default):
                        continue
                target = stmt.targets[0]
                if isinstance(target, ast.Tuple) and target.elts:
                    target = target.elts[0]
                if not isinstance(target, ast.Name):
                    continue
                if any(isinstance(n, ast.Call) and ast.unparse(n.func).split(".")[0] == target.id
                       for s in body[i+1:] for n in ast.walk(s)):
                    line = doc.count("\n", 0, block.start(1)) + stmt.lineno
                    return Extractor(profile, file.path, doc).evidence(line)


def iteration_field(call):
    """Both range(n) and range(1, n + 1) execute n times for positive integers."""
    if not isinstance(call, ast.Call) or ast.unparse(call.func) != "range" or call.keywords:
        return
    if len(call.args) == 1:
        count = call.args[0]
    elif (len(call.args) == 2 and ast.unparse(call.args[0]) == "1"
          and isinstance(call.args[1], ast.BinOp) and isinstance(call.args[1].op, ast.Add)
          and ast.unparse(call.args[1].right) == "1"):
        count = call.args[1].left
    else:
        return
    if isinstance(count, ast.Attribute) and isinstance(count.value, ast.Name):
        return count


def positive_default(parser, ns, field):
    """Track the parser that produced the namespace up to parse_args()."""
    if parser.decorator_list or ast.unparse(parser.body[-1]) != f"return {ns}":
        return
    parses = [s for s in parser.body if isinstance(s, ast.Assign) and len(s.targets) == 1
              and ast.unparse(s.targets[0]) == ns and isinstance(s.value, ast.Call)
              and isinstance(s.value.func, ast.Attribute) and s.value.func.attr == "parse_args"
              and not s.value.args and not s.value.keywords]
    if len(parses) != 1:
        return
    parse = parses[0]
    owner = ast.unparse(parse.value.func.value)
    if any(isinstance(n, ast.Attribute) and n.attr == field and not isinstance(n.ctx, ast.Load)
           for n in ast.walk(parser)):
        return
    source = None
    for stmt in parser.body[:parser.body.index(parse)]:
        for call in (node for node in ast.walk(stmt) if isinstance(node, ast.Call)):
            method = ast.unparse(call.func)
            if method not in (owner + ".add_argument", owner + ".set_defaults"):
                continue
            opts = {k.arg: k.value for k in call.keywords}
            if None in opts:
                return
            if method.endswith(".add_argument"):
                if not any(isinstance(a, ast.Constant) and isinstance(a.value, str)
                           and a.value.lstrip("-").replace("-", "_") == field for a in call.args):
                    continue
                if (source or set(opts) - {"type", "default", "help"}
                        or ("type" in opts and ast.unparse(opts["type"]) != "int")):
                    return
                value = opts.get("default")
            elif field in opts:
                if not source:
                    return
                value = opts[field]
            else:
                continue
            if not isinstance(stmt, ast.Expr) or stmt.value is not call:
                return
            source = call
    if source and isinstance(value, ast.Constant) and type(value.value) is int and value.value > 0:
        return source


def empty_input(expr, prior):
    """Resolve local aliases without iterating over data or executing constructors."""
    while isinstance(expr, ast.Name):
        match = next((i for i in reversed(range(len(prior))) if isinstance(prior[i], ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == expr.id for t in prior[i].targets)), None)
        if match is None:
            return False
        expr, prior = prior[match].value, prior[:match]
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        return not expr.elts
    if isinstance(expr, ast.Dict):
        return not expr.keys
    return isinstance(expr, ast.Call) and ast.unparse(expr) in {"range(0)", "list()", "tuple()", "set()"}


def epoch_transfer(tree, main, functions):
    """Only a positive default epoch count and an unconditional first-batch use."""
    from .evidence_agent import writes
    if writes(tree.body, "range"):
        return
    for i, loop in enumerate(main.body):
        if not isinstance(loop, ast.For):
            continue
        field = iteration_field(loop.iter)
        if not field:
            continue
        prior = main.body[:i]
        if any(isinstance(n, (ast.Return, ast.Raise)) for s in prior for n in ast.walk(s)):
            continue
        ns = field.value.id
        bound = writes(prior, ns)
        if len(bound) != 1 or any(isinstance(n, ast.Attribute) and n.attr == field.attr
                                  and not isinstance(n.ctx, ast.Load) for s in prior for n in ast.walk(s)):
            continue
        init = next((s for s in prior if isinstance(s, ast.Assign) and s.targets == bound
                     and isinstance(s.value, ast.Call)), None)
        if not init:
            continue
        parser = functions.get(ast.unparse(init.value.func))
        decl = positive_default(parser, ns, field.attr) if parser else None
        if not decl:
            continue
        for stmt in loop.body:
            if not isinstance(stmt, (ast.Expr, ast.Assign)):
                break
            if not isinstance(stmt.value, ast.Call) or not stmt.value.args:
                continue
            train = functions.get(ast.unparse(stmt.value.func))
            if not train or train.decorator_list or not train.args.args or writes(tree.body, train.name) != [train]:
                continue
            if empty_input(stmt.value.args[0], prior + loop.body[:loop.body.index(stmt)]):
                continue
            loader = train.args.args[0].arg
            for batch in train.body:
                if isinstance(batch, (ast.If, ast.Return, ast.Raise, ast.Try)):
                    break
                if not isinstance(batch, ast.For):
                    continue
                if writes(train.body[:train.body.index(batch)], loader):
                    continue
                if ast.unparse(batch.iter) not in (loader, f"enumerate({loader})"):
                    continue
                items = {n.id for n in ast.walk(batch.target) if isinstance(n, ast.Name)}
                for transfer in batch.body:
                    if not isinstance(transfer, (ast.Expr, ast.Assign)):
                        break
                    call = transfer.value
                    if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                            and call.func.attr == "cuda" and ast.unparse(call.func.value) in items):
                        return transfer.lineno, (decl.lineno, loop.lineno, stmt.lineno, batch.lineno)
