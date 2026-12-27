"""Conservative checkpoint resolution for default Python entry points."""
import ast
import re

from .models import StartupFact
from .stage_analyzer import repo_path


def main_body(tree):
    for node in tree.body:
        if isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'":
            yield from node.body
        else:
            yield node


def unique_import(tree, name, before, writes):
    bound = writes(tree.body, name)
    return len(bound) == 1 and any(
        isinstance(n, ast.Import) and bound[0] in n.names and bound[0].name == name
        and n.lineno < before for n in tree.body)


def default_path(tree, body, use, arg, writes):
    if any(isinstance(n, ast.NamedExpr) for n in ast.walk(use)):
        return
    if isinstance(arg, ast.JoinedStr):
        fields = [v for v in arg.values if isinstance(v, ast.FormattedValue)]
        if len(fields) != 1 or fields[0].conversion != -1 or fields[0].format_spec:
            return
        attr = fields[0].value
    else:
        attr = arg
    if not isinstance(attr, ast.Attribute) or not isinstance(attr.value, ast.Name):
        return
    namespace = attr.value.id
    prior = body[:body.index(use)]
    if not unique_import(tree, "argparse", use.lineno, writes):
        return
    bound = writes(prior, namespace)
    if len(bound) != 1:
        return
    parse = next((n for n in prior if isinstance(n, ast.Assign) and n.targets == bound), None)
    if not parse or not isinstance(parse.value, ast.Call):
        return
    return parser_default(tree, prior, parse, namespace, attr, arg, writes)


def parser_default(tree, prior, parse, namespace, attr, arg, writes):
    fn = parse.value.func
    if not isinstance(fn, ast.Attribute) or not isinstance(fn.value, ast.Name):
        return
    parser = fn.value.id
    if ast.unparse(parse.value) != f"{parser}.parse_args()":
        return
    owners = writes(prior, parser)
    if len(owners) != 1:
        return
    init = next((n for n in prior if isinstance(n, ast.Assign) and n.targets == owners), None)
    if (not init or init.lineno >= parse.lineno or not isinstance(init.value, ast.Call)
            or ast.unparse(init.value.func) != "argparse.ArgumentParser"
            or any(k.arg not in ("description", "prog", "add_help") for k in init.value.keywords)):
        return
    matches = []
    for stmt in prior[prior.index(init)+1:]:
        if stmt is parse:
            continue
        # Reading a namespace attribute is safe. Passing the namespace itself
        # or assigning/deleting an attribute could change the selected value.
        reads = {n.value for n in ast.walk(stmt) if isinstance(n, ast.Attribute)
                 and isinstance(n.ctx, ast.Load) and not n.attr.startswith("__")}
        if any(isinstance(n, ast.Name) and n.id == namespace and n not in reads
               for n in ast.walk(stmt)):
            return
        if not any(isinstance(n, ast.Name) and n.id == parser for n in ast.walk(stmt)):
            continue
        if (stmt.lineno > parse.lineno or not isinstance(stmt, ast.Expr)
                or not isinstance(stmt.value, ast.Call) or ast.unparse(stmt.value.func) != parser + ".add_argument"):
            return
        call = stmt.value
        if any(not isinstance(a, ast.Constant) or not isinstance(a.value, str) for a in call.args):
            return
        opts = {k.arg: k.value for k in call.keywords}
        dest = opts.get("dest")
        if None in opts or (dest and (not isinstance(dest, ast.Constant) or dest.value == attr.attr)):
            return
        if not any(a.value.lstrip("-").replace("-", "_") == attr.attr for a in call.args):
            continue
        if (len(call.args) != 1 or not call.args[0].value.startswith("--")
                or set(opts) - {"type", "default", "choices", "help", "metavar"}
                or ("type" in opts and (ast.unparse(opts["type"]) != "str" or writes(tree.body, "str")))):
            return
        default = opts.get("default")
        if not isinstance(default, ast.Constant) or not isinstance(default.value, str):
            return
        if isinstance(arg, ast.JoinedStr) and not re.fullmatch(r"[A-Za-z0-9_-]+", default.value):
            return
        choices = opts.get("choices")
        if choices and (not isinstance(choices, (ast.List, ast.Tuple)) or not any(
                isinstance(c, ast.Constant) and c.value == default.value for c in choices.elts)):
            return
        matches.append((stmt, default.value))
    if len(matches) == 1:
        declaration, value = matches[0]
        if isinstance(arg, ast.JoinedStr):
            value = "".join(value if isinstance(v, ast.FormattedValue) else v.value for v in arg.values)
        return value, declaration, parse


def forwarded_path(tree, body, fn, use, arg, writes):
    if (fn.decorator_list or fn.args.vararg or fn.args.kwarg or writes(tree.body, fn.name) != [fn]
            or writes(fn.body[:fn.body.index(use)], arg.id)):
        return
    params = [p.arg for p in fn.args.args]
    if arg.id not in params or fn.args.posonlyargs or arg.id == "torch":
        return
    refs = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == fn.name]
    if len(refs) != 1 or any(isinstance(n, ast.NamedExpr) for n in ast.walk(use)):
        return
    caller = next((s for s in body if isinstance(s, (ast.Assign, ast.Expr))
                   and isinstance(s.value, ast.Call) and s.value.func is refs[0]), None)
    if not caller or caller.lineno <= fn.lineno:
        return
    call = caller.value
    if any(isinstance(a, ast.Starred) for a in call.args) or any(not k.arg for k in call.keywords):
        return
    index = params.index(arg.id)
    values = call.args[index:index+1] + [k.value for k in call.keywords if k.arg == arg.id]
    if len(values) == 1 and isinstance(values[0], ast.Constant) and isinstance(values[0].value, str):
        return values[0].value, caller, fn


def resolve_checkpoint(tree, line, extractor, writes):
    if not unique_import(tree, "torch", line, writes):
        return
    body = list(main_body(tree))
    for scope in [tree, *(s for s in tree.body if isinstance(s, ast.FunctionDef))]:
        for use in body if scope is tree else scope.body:
            if use.lineno != line or not isinstance(use, (ast.Assign, ast.Expr)):
                continue
            calls = [c for c in ast.walk(use) if isinstance(c, ast.Call) and ast.unparse(c.func) == "torch.load"]
            if len(calls) != 1 or not calls[0].args:
                return
            arg = calls[0].args[0]
            if isinstance(arg, (ast.JoinedStr, ast.Attribute)):
                if scope is not tree and (scope.decorator_list or ast.unparse(scope.args)):
                    return
                result = default_path(tree, body if scope is tree else scope.body, use, arg, writes)
            elif scope is not tree and isinstance(arg, ast.Name) and not any(
                    isinstance(p, ast.arg) and p.arg == "torch" for p in ast.walk(scope.args)):
                result = forwarded_path(tree, body, scope, use, arg, writes)
            else:
                return
            if not result:
                return
            path, origin, step = result
            if path.isprintable() and repo_path(path):
                return StartupFact(kind="input", value=repo_path(path),
                    evidence=extractor.evidence(origin.lineno, origin.end_lineno),
                    trace=[extractor.evidence(step.lineno), extractor.evidence(use.lineno, use.end_lineno)])


def rooted_weights(tree, extractor, entry):
    """Verify a script-relative default forwarded by run(**vars(opt))."""
    from pathlib import PurePosixPath
    guards = [s for s in tree.body if isinstance(s, ast.If)
              and ast.unparse(s.test) == "__name__ == '__main__'"]
    if len(guards) != 1 or [ast.unparse(s) for s in guards[0].body] != ["opt = parse_opt()", "main(opt)"]:
        return
    funcs = {}
    for name in ("parse_opt", "main", "run"):
        matches = [s for s in tree.body if isinstance(s, ast.FunctionDef) and s.name == name]
        if len(matches) != 1:
            return
        funcs[name] = matches[0]
    main, parse, run = (funcs[n] for n in ("main", "parse_opt", "run"))
    if (ast.unparse(main.args) != "opt" or ast.unparse(main.body[-1]) != "run(**vars(opt))"
            or [ast.unparse(n) for n in parse.body if isinstance(n, ast.Return)] != ["return opt"]):
        return
    for fn in (main, parse, run):
        for node in ast.walk(fn):
            if isinstance(node, ast.Attribute) and node.attr == "weights" and not isinstance(node.ctx, ast.Load):
                return
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "set_defaults":
                return
    roots = [n for n in tree.body if isinstance(n, ast.Assign)
             and any(ast.unparse(t) in ("FILE", "ROOT") for t in n.targets)]
    defs = [ast.unparse(n) for n in roots]
    base = ["FILE = Path(__file__).resolve()", "ROOT = FILE.parents[0]"]
    if defs not in (base, base + ["ROOT = Path(os.path.relpath(ROOT, Path.cwd()))"]):
        return
    for name, count in (("FILE", 1), ("ROOT", len(roots)-1), ("opt", 2), ("weights", 0)):
        if sum(isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Store)
               for n in ast.walk(tree)) != count:
            return
    declarations = [s.value for s in parse.body if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
                    and ast.unparse(s.value.func) == "parser.add_argument" and s.value.args
                    and ast.unparse(s.value.args[0]) == "'--weights'"]
    parses = [s for s in parse.body if ast.unparse(s) == "opt = parser.parse_args()"]
    if len(declarations) != 1 or len(parses) != 1 or declarations[0].lineno >= parses[0].lineno:
        return
    options = {k.arg: k.value for k in declarations[0].keywords}
    default = options.get("default")
    if (set(options) - {"default", "type", "help", "nargs"} or
            ("type" in options and ast.unparse(options["type"]) != "str") or
            not isinstance(default, ast.BinOp) or not isinstance(default.op, ast.Div)
            or ast.unparse(default.left) != "ROOT" or not isinstance(default.right, ast.Constant)
            or not isinstance(default.right.value, str) or not repo_path(default.right.value)):
        return
    params = dict(zip((a.arg for a in reversed(run.args.args)), reversed(run.args.defaults)))
    if "weights" not in params or ast.unparse(params["weights"]) != ast.unparse(default):
        return
    sink = next((s for s in run.body if isinstance(s, ast.Assign) and isinstance(s.value, ast.Call)
                 and ast.unparse(s.value.func) in ("DetectMultiBackend", "attempt_load")
                 and s.value.args and ast.unparse(s.value.args[0]) == "weights"), None)
    if sink:
        return StartupFact(kind="input", value=str(PurePosixPath(entry).parent / default.right.value),
                           evidence=extractor.evidence(default.lineno),
                           trace=[extractor.evidence(n.lineno) for n in (roots[1], parses[0], main.body[-1], sink)])


def shared_checkpoint(profile, stages, read):
    """Require all examples to agree with a parser default reaching a checkpoint keyword."""
    from .evidence_agent import writes
    from .extract import Extractor
    from .stage_analyzer import parse_command

    path = stages[0].entrypoint
    source = read(path)
    if not source:
        return
    try:
        tree = ast.parse(source)
        guard, = [s for s in tree.body if isinstance(s, ast.If)
                  and ast.unparse(s.test) == "__name__ == '__main__'"]
        entry = guard.body[-1]
        fn, = [s for s in tree.body if isinstance(s, ast.FunctionDef)
               and ast.unparse(entry) == s.name + "()" and not s.decorator_list]
        if writes(tree.body, fn.name) != [fn]:
            return
        for stmt in fn.body:
            if not isinstance(stmt, ast.Assign) or not isinstance(stmt.value, ast.Call):
                continue
            for kw in stmt.value.keywords:
                if kw.arg not in ("ckpt_path", "checkpoint_path") or not isinstance(kw.value, ast.Attribute):
                    continue
                result = default_path(tree, fn.body, stmt, kw.value, writes)
                if not result:
                    continue
                default, decl, parse = result
                flag = decl.value.args[0].value
                value = repo_path(default)
                if not value or not value.endswith((".pt", ".pth", ".ckpt", ".safetensors")):
                    continue
                for stage in stages:
                    args = parse_command(stage.command)[1]
                    positions = [i for i, token in enumerate(args) if token.partition("=")[0] == flag]
                    if len(positions) != 1 or "--" in args:
                        return
                    i = positions[0]
                    _, eq, provided = args[i].partition("=")
                    if not eq and i + 1 < len(args):
                        provided = args[i + 1]
                    if repo_path(provided) != value:
                        return
                ex = Extractor(profile, path, source)
                literal = next(k.value for k in decl.value.keywords if k.arg == "default")
                return StartupFact(kind="input", value=value, evidence=ex.evidence(literal.lineno),
                                   trace=[ex.evidence(parse.lineno), ex.evidence(kw.lineno),
                                          *(s.evidence for s in stages[:8])])
    except (SyntaxError, ValueError, RecursionError):
        return


def state_dict_input(tree, extractor):
    """A parsed default passed to a resolver whose result feeds load_state_dict."""
    from .evidence_agent import writes
    from .cli_forwarding import direct, target
    guards = [n for n in tree.body if isinstance(n, ast.If) and ast.unparse(n.test) == "__name__ == '__main__'"]
    if len(guards) != 1:
        return
    body = guards[0].body
    matches = []
    for use, call in direct(body):
        if not (isinstance(call.func, ast.Attribute) and call.func.attr == 'load_state_dict' and call.args):
            continue
        state = call.args[0]
        if isinstance(state, ast.Subscript) and isinstance(state.slice, ast.Constant):
            state = state.value
        if not isinstance(state, ast.Name):
            continue
        prior = body[:body.index(use)]
        if len(writes(prior, state.id)) != 1:
            continue
        for load, resolver in direct(prior):
            if (target(load) != state.id or len(resolver.args) != 1 or resolver.keywords
                    or not isinstance(resolver.func, ast.Name)):
                continue
            bound = writes(tree.body, resolver.func.id)
            if len(bound) != 1 or not any(isinstance(n, ast.ImportFrom) and bound[0] in n.names
                                           and n.lineno < load.lineno for n in tree.body):
                continue
            arg = resolver.args[0]
            if not isinstance(arg, ast.Attribute) or not isinstance(arg.value, ast.Name):
                continue
            if any(not preserves_state(stmt, call.args[0], state.id) for stmt in prior[prior.index(load)+1:]):
                continue
            binding = helper_default(tree, prior[:prior.index(load)], arg, writes)
            if not binding:
                continue
            path, declaration, parse, invoke = binding
            if not repo_path(path) or not path.lower().endswith(('.pt', '.pth', '.ckpt', '.safetensors', '.bin')):
                continue
            ev = extractor.evidence
            matches.append(StartupFact(kind='input', value=repo_path(path),
                input_option=declaration.value.args[0].value, evidence=ev(declaration.lineno),
                trace=[ev(n.lineno) for n in (parse, invoke, load, use)]))
    if len(matches) == 1:
        return matches[0]


def helper_default(tree, prior, arg, writes):
    namespace = arg.value.id
    names = writes(prior, namespace)
    if len(names) != 1:
        return
    invoke = next((s for s in prior if isinstance(s, ast.Assign) and s.targets == names), None)
    if not invoke or not isinstance(invoke.value, ast.Call):
        return
    call = invoke.value
    if call.args or call.keywords or not isinstance(call.func, ast.Name):
        return
    defs = writes(tree.body, call.func.id)
    if len(defs) != 1 or not isinstance(defs[0], ast.FunctionDef) or defs[0] not in tree.body:
        return
    fn = defs[0]
    if (fn.decorator_list or ast.unparse(fn.args) or fn.lineno >= invoke.lineno
            or not unique_import(tree, 'argparse', invoke.lineno, writes)):
        return
    parse = fn.body[-1]
    if (not isinstance(parse, ast.Return) or not isinstance(parse.value, ast.Call)
            or any(not isinstance(s, (ast.Expr, ast.Assign)) for s in fn.body[:-1])):
        return
    for stmt in prior[prior.index(invoke)+1:]:
        reads = {n.value for n in ast.walk(stmt) if isinstance(n, ast.Attribute)
                 and isinstance(n.ctx, ast.Load) and not n.attr.startswith('__')}
        if any(isinstance(n, ast.Name) and n.id == namespace and n not in reads for n in ast.walk(stmt)):
            return
    result = parser_default(tree, fn.body, parse, namespace, arg, arg, writes)
    if result:
        return (*result, invoke)


def preserves_state(stmt, selected, name):
    if not any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(stmt)):
        return True
    # Removing a nested tensor key does not replace the selected state dictionary.
    if not isinstance(stmt, ast.Delete) or not isinstance(selected, ast.Subscript):
        return False
    return all(isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Constant)
               and ast.unparse(t.value) == ast.unparse(selected) for t in stmt.targets)
