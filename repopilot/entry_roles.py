"""Evidence that an evaluation command and default training share a Python file."""
import ast
from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingRoute:
    function: str
    namespace: str
    option: str
    evidence: tuple[int, ...]
    device: tuple[str, int] | None
    flag_only: bool

    def enabled_by(self, args):
        positions = [i for i, arg in enumerate(args) if arg.partition("=")[0] == self.option]
        if len(positions) != 1:
            return False
        index = positions[0]
        if "--" in args[:index]:
            return False
        _, equals, value = args[index].partition("=")
        following = args[index + 1] if index + 1 < len(args) else None
        if self.flag_only:
            return not equals and (following is None or following.startswith("-"))
        return (value if equals else following or "").lower() in ("true", "1")


def parser_body(init, functions):
    """Follow a single parent parser or a directly constructed parser."""
    if not (isinstance(init, ast.Assign) and len(init.targets) == 1 and isinstance(init.targets[0], ast.Name)
            and isinstance(init.value, ast.Call)):
        return
    if ast.unparse(init.value.func) == "argparse.ArgumentParser":
        parents = [k.value for k in init.value.keywords if k.arg == "parents"]
        if not parents:
            return init.targets[0].id, []
        if len(parents) != 1 or not isinstance(parents[0], (ast.List, ast.Tuple)) or len(parents[0].elts) != 1:
            return
        call = parents[0].elts[0]
    else:
        call = init.value
    if not isinstance(call, ast.Call) or call.args or call.keywords:
        return
    fn = functions.get(ast.unparse(call.func))
    if not fn or fn.decorator_list or len(fn.body) < 2:
        return
    parent = parser_body(fn.body[0], {})
    if not parent or ast.unparse(fn.body[-1]) != "return " + parent[0]:
        return
    return parent[0], fn.body[1:-1]


def declarations(owner, body):
    for stmt in body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Tuple) and len(stmt.value.elts) == 1:
            stmt = ast.Expr(value=stmt.value.elts[0])
        if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                and ast.unparse(stmt.value.func) == owner + ".add_argument"):
            raise ValueError("Unverified parser mutation")
        call = stmt.value
        if any(k.arg is None for k in call.keywords):
            raise ValueError("Dynamic parser options")
        opts = {k.arg: k.value for k in call.keywords}
        dest = opts.get("dest")
        if dest and not (isinstance(dest, ast.Constant) and isinstance(dest.value, str)):
            raise ValueError("Dynamic option destination")
        for arg in call.args:
            if not isinstance(arg, ast.Constant) or not isinstance(arg.value, str):
                raise ValueError("Dynamic option name")
            if arg.value.startswith("--"):
                field = dest.value if dest else arg.value[2:].replace("-", "_")
                yield field, (arg.value, opts, call.lineno)


def training_call(statements):
    for stmt in statements:
        if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
            return
        if isinstance(stmt, ast.For):
            if ast.unparse(stmt.iter) in ("range(0)", "[]", "()"):
                continue
            line = training_call(stmt.body)
            if line:
                return line
        if isinstance(stmt, (ast.Expr, ast.Assign)) and isinstance(stmt.value, ast.Call):
            name = ast.unparse(stmt.value.func)
            if name in ("train", "train_one_epoch", "optimizer.step", "trainer.fit", "trainer.train"):
                return stmt.lineno


def training_route(tree):
    from .checkpoint_paths import unique_import
    from .evidence_agent import writes
    guards = [n for n in tree.body if isinstance(n, ast.If) and ast.unparse(n.test) == "__name__ == '__main__'"]
    if len(guards) != 1 or not unique_import(tree, "argparse", guards[0].lineno, writes):
        return
    body = guards[0].body
    if len(body) < 3 or not isinstance(body[-1], ast.Expr):
        return
    call = body[-1].value
    if not (isinstance(call, ast.Call) and not call.keywords and len(call.args) == 1
            and isinstance(call.args[0], ast.Name)):
        return
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    fn = functions.get(ast.unparse(call.func))
    if not fn or len(fn.args.args) != 1 or fn.decorator_list or writes(tree.body, fn.name) != [fn]:
        return
    actual, ns = call.args[0].id, fn.args.args[0].arg
    if writes(fn.body, ns):
        return
    init = body[0]
    parent = parser_body(init, functions)
    if not parent:
        return
    owner = init.targets[0].id
    parse = next((s for s in body if ast.unparse(s) == f"{actual} = {owner}.parse_args()"), None)
    if not parse or writes(body, actual) != parse.targets:
        return
    try:
        options = list(declarations(*parent)) + list(declarations(owner, body[1:body.index(parse)]))
    except ValueError:
        return
    if len(dict(options)) != len(options):
        return
    options = dict(options)
    touched = {n.attr for s in [*body[body.index(parse)+1:], *fn.body] for n in ast.walk(s)
               if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
               and n.value.id in (actual, ns) and not isinstance(n.ctx, ast.Load)}
    for i, branch in enumerate(fn.body):
        if isinstance(branch, (ast.Return, ast.Raise)):
            return
        if not (isinstance(branch, ast.If) and isinstance(branch.test, ast.Attribute)
                and ast.unparse(branch.test.value) == ns and not branch.orelse
                and isinstance(branch.body[-1], ast.Return)):
            continue
        field = branch.test.attr
        if field in touched or field not in options:
            continue
        option, opts, declaration = options[field]
        action = ast.unparse(opts.get("action", ast.Constant(None)))
        if action not in ("None", "'store_true'"):
            continue
        default = opts.get("default", ast.Constant(False if action == "'store_true'" else None))
        if "required" in opts or not isinstance(default, ast.Constant) or default.value is not False:
            continue
        line = training_call(fn.body[i+1:])
        if not line:
            continue
        device = None
        if "device" in options and "device" not in touched:
            _, settings, loc = options["device"]
            value = settings.get("default")
            if (isinstance(value, ast.Constant) and value.value in ("cuda", "cuda:0", "cpu", "mps")
                    and "action" not in settings and ("type" not in settings or ast.unparse(settings["type"]) == "str")):
                device = value.value, loc
        return TrainingRoute(fn.name, ns, option, (declaration, parse.lineno, call.lineno, branch.lineno, line),
                             device, action == "'store_true'")
