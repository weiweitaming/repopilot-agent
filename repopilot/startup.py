"""Bounded static tracing of Python entry points. Repository files are always data."""
import ast
from pathlib import PurePosixPath
import re
import sys

from .conditional_devices import cli_guard, common_return, guarded_transfer, same_transfer
from .extract import Extractor
from .entry_evidence import epoch_transfer, library_loader
from .entry_roles import training_route
from .device_routes import Choice, automatic, documents_cpu, explicit_selector, forwarded_device
from .models import StartupFact
from .parameter_binding import defaults, supplied
from .stage_analyzer import parse_command, repo_path


def imported_device_default(tree, call, child, symbol):
    """Only bind a literal default at a unique direct import and call site."""
    if not isinstance(call.func, ast.Name):
        return
    from .checkpoint_paths import unique_import
    from .evidence_agent import writes
    name = call.func.id
    imports = writes(tree.body, name)
    if (len(imports) != 1 or not isinstance(imports[0], ast.alias)
            or not any(isinstance(n, ast.ImportFrom) and imports[0] in n.names for n in tree.body)
            or any(isinstance(n, ast.arg) and n.arg == name for n in ast.walk(tree))
            or [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == name] != [call.func]):
        return
    defs = writes(child.body, symbol)
    if len(defs) != 1 or not isinstance(defs[0], ast.FunctionDef) or defs[0] not in child.body:
        return
    fn = defs[0]
    if fn.decorator_list:
        return
    provided = supplied(fn, call)
    if provided is None:
        return
    bindings = {}
    for param, default in defaults(fn).items():
        if param in provided or writes(fn.body, param):
            continue
        value = default
        if (isinstance(value, ast.Call) and ast.unparse(value.func) == "torch.device"
                and len(value.args) == 1 and not value.keywords
                and unique_import(child, "torch", fn.lineno, writes)):
            value = value.args[0]
        if isinstance(value, ast.Constant) and value.value in ("cuda", "cuda:0", "mps", "cpu"):
            bindings[param] = value.value, default.lineno
    return bindings


def checkpoint_saves(body):
    """Potential writes only. Resolve a literal join used by the next save in the same block."""
    for index, statement in enumerate(body):
        if isinstance(statement, (ast.If, ast.For, ast.While)):
            yield from checkpoint_saves(statement.body)
            yield from checkpoint_saves(statement.orelse)
        if not isinstance(statement, ast.Expr) or not isinstance(statement.value, ast.Call):
            continue
        call = statement.value
        if ast.unparse(call.func) != "torch.save" or len(call.args) < 2:
            continue
        dest = call.args[1]
        start = call.lineno
        if isinstance(dest, ast.Name) and index:
            binding = body[index - 1]
            if not (isinstance(binding, ast.Assign) and len(binding.targets) == 1
                    and isinstance(binding.targets[0], ast.Name) and binding.targets[0].id == dest.id):
                continue
            dest, start = binding.value, binding.lineno
        if not (isinstance(dest, ast.Call) and ast.unparse(dest.func) == "os.path.join"
                and len(dest.args) == 2 and not dest.keywords and ast.unparse(dest.args[0]) == "args.save_dir"):
            continue
        leaf = dest.args[1]
        if isinstance(leaf, ast.Constant) and isinstance(leaf.value, str) and repo_path(leaf.value):
            yield leaf.value, start, call.end_lineno


def trace_startup(profile, stage, sources, read, *, links=None):
    facts = []
    cli_uses = {}
    visited = set()
    modules = {}
    bindings = {}
    entry = stage.entrypoint
    roots = [PurePosixPath(entry).parent, PurePosixPath("."), PurePosixPath("src")]

    def add(kind, value, evidence, trace=()):
        fact = StartupFact(kind=kind, value=value, evidence=evidence, trace=list(trace))
        if fact not in facts:
            facts.append(fact)

    cpu_overrides = []
    def backend(value, evidence, trace=()):
        name = value.partition(":")[0].lower()
        if name in ("cuda", "mps"):
            add("default_backend" if evidence in cpu_overrides else "backend", name, evidence, trace)
        elif name != "cpu":
            add("unresolved", "device selection", evidence)

    parsed = parse_command(stage.command or "")
    args = parsed[1] if parsed else []
    tasks = [v for flag, v in zip(args, args[1:]) if flag == "--task"]

    def task_test(expr):
        if len(tasks) != 1:
            return None
        if isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.Or):
            terms = [task_test(x) for x in expr.values]
            return True if True in terms else None if None in terms else False
        if (isinstance(expr, ast.Compare) and len(expr.ops) == 1 and isinstance(expr.ops[0], ast.In)
                and isinstance(expr.left, ast.Constant) and isinstance(expr.left.value, str)
                and ast.unparse(expr.comparators[0]) == "args.task"):
            return expr.left.value in tasks[0]
        return None

    selections = {}
    used = set()
    for index, arg in enumerate(args):
        if arg == "--":
            break
        option, _, value = arg.partition("=")
        if option not in {"--config", "--device"}:
            continue
        value = value or (args[index + 1] if index + 1 < len(args) else "")
        if option == "--device":
            selections["device"] = value, stage.evidence
            continue
        path = repo_path(value)
        if path:
            path = str(PurePosixPath(stage.evidence.path).parent / path)
        config = read(path) if path else None
        matches = []
        if config:
            for number, line in enumerate(config.splitlines(), 1):
                match = re.fullmatch(r"""\s*[{]?\s*["']?device["']?\s*[:=]\s*["']?([\w:]+)["']?\s*[,}]?\s*(?:#.*)?""", line)
                if match:
                    matches.append((match[1], Extractor(profile, path, config).evidence(number)))
        if len(matches) == 1:
            selections["config"] = matches[0]
        else:
            add("unresolved", "selected config", stage.evidence)

    def resolve(name, level, path, evidence):
        bases = roots if not level else [PurePosixPath(path).parents[level - 1]]
        for root in bases:
            stem = root / name.replace(".", "/")
            for candidate in (str(stem / "__init__.py"), str(stem) + ".py"):
                if candidate in sources:
                    for parent in reversed(stem.parents):
                        init = str(parent / "__init__.py")
                        if init in sources and parent != root and parent.is_relative_to(root):
                            visit(init)
                    visit(candidate)
                    return candidate
        module = name.split(".")[0]
        if level:
            add("unresolved", name or "relative import", evidence)
        elif module not in sys.stdlib_module_names:
            add("module", module, evidence)
        return None

    def visit(path, function=None, trace=(), device_defaults=None):
        key = path, function
        if key in visited:
            return
        if len(visited) >= 128:
            add("unresolved", "trace limit", stage.evidence)
            return
        visited.add(key)
        if path not in modules:
            content = read(path)
            if content is None:
                add("unresolved", path, stage.evidence)
                return
            tree = ast.parse(content)
            modules[path] = tree, Extractor(profile, path, content)
            bindings[path] = {node.name: (path, node.name) for node in tree.body if isinstance(node, ast.FunctionDef)}
        tree, extractor = modules[path]
        body = tree.body
        if path == entry and not function and stage.kind == "inference":
            from .cli_forwarding import routes
            for use, fact in routes(tree, stage, args, extractor):
                if use is None:
                    facts.append(fact)
                    add("unresolved", "Fire CLI dispatch", stage.evidence)
                else:
                    cli_uses[use] = fact
        if function:
            body = next((node.body for node in body if isinstance(node, ast.FunctionDef)
                         and node.name == function), None)
            if body is None and function in bindings[path]:
                child, symbol = bindings[path][function]
                if child != path and symbol:
                    export = next((n for n in tree.body if isinstance(n, ast.ImportFrom)
                                   and any((a.asname or a.name) == function for a in n.names)), None)
                    if export:
                        visit(child, symbol, (*trace, extractor.evidence(export.lineno)))
                        return
            if body is None:
                cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == function), None)
                if cls:
                    body = next((n.body for n in cls.body if isinstance(n, ast.FunctionDef)
                                 and n.name == "__init__"), None)
            if body is None:
                add("unresolved", function, stage.evidence)
                return
        names = bindings[path].copy() if function else bindings[path]
        values = {param: (value, extractor.evidence(line))
                  for param, (value, line) in (device_defaults or {}).items()}

        role = None
        if (function and path == entry and stage.kind == "training" and not stage.command
                and stage.discovery == "model_candidate"):
            role = training_route(tree)

        def device_value(expr, evidence):
            if isinstance(expr, ast.IfExp):
                return automatic(expr, evidence)
            if isinstance(expr, ast.Call) and expr.args and "device" in selections:
                binding = names.get(ast.unparse(expr.func))
                if binding and binding[0] in modules and ast.unparse(expr.args[0]) in {"device", "args.device"}:
                    child, child_extractor = modules[binding[0]]
                    fn = next((n for n in child.body if isinstance(n, ast.FunctionDef) and n.name == binding[1]), None)
                    if fn:
                        forwarded = (path == entry and len(expr.args) == 1 and not expr.keywords
                                     and ast.unparse(expr.args[0]) == "device"
                                     and forwarded_device(tree, function, expr, trace))
                        choice = explicit_selector(fn, child_extractor, selections["device"], evidence,
                                                   forwarded=forwarded)
                        if choice:
                            used.add("device")
                            return choice
            if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
                return expr.value, evidence
            if isinstance(expr, ast.JoinedStr) and expr.values and isinstance(expr.values[0], ast.Constant):
                prefix = expr.values[0].value
                if prefix in {"cuda:", "mps:"}:
                    return prefix, evidence
            if isinstance(expr, ast.Attribute) and ast.unparse(expr) == "self.device":
                return values.get("self.device")
            if isinstance(expr, ast.Name):
                return values.get(expr.id)
            if isinstance(expr, ast.Call) and ast.unparse(expr.func) == "torch.device" and expr.args:
                return device_value(expr.args[0], evidence)
            if isinstance(expr, ast.Attribute) and expr.attr == "device":
                if (role and role.function == function and role.device
                        and ast.unparse(expr.value) == role.namespace):
                    value, line = role.device
                    return value, extractor.evidence(line)
                key = "config" if ast.unparse(expr.value) in {"cfg", "config"} else "device"
                used.add(key)
                return selections.get(key)
            if isinstance(expr, ast.Subscript) and ast.unparse(expr) in {"config['device']", "cfg['device']"}:
                used.add("config")
                return selections.get("config")
            return None

        def walk(statements):
            for node in statements:
                evidence = extractor.evidence(node.lineno)
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    for alias in node.names:
                        plain = isinstance(node, ast.Import)
                        module = alias.name if plain else node.module or ""
                        level = 0 if plain else node.level
                        if level > len(PurePosixPath(path).parents):
                            add("unresolved", module, evidence)
                            continue
                        child = resolve(module, level, path, evidence)
                        if child:
                            symbol = None if plain else alias.name
                            if symbol and child.endswith("__init__.py"):
                                sibling = str(PurePosixPath(child).parent / (symbol + ".py"))
                                if sibling in sources:
                                    visit(sibling)
                                    child, symbol = sibling, None
                            names[alias.asname or alias.name] = child, symbol
                            if links is not None and symbol and child in modules:
                                links[path, node.lineno, alias.asname or alias.name] = child, symbol
                    continue
                if isinstance(node, ast.With):
                    # The context manager may bind a new value over a device variable.
                    for item in node.items:
                        if item.optional_vars:
                            for bound in ast.walk(item.optional_vars):
                                if isinstance(bound, ast.Name):
                                    values.pop(bound.id, None)
                    walk(node.body)
                    continue
                if isinstance(node, ast.If):
                    if ast.unparse(node.test) == "__name__ == '__main__'":
                        walk(node.body if path == entry else node.orelse)
                    elif (selected := task_test(node.test)) is not None:
                        walk(node.body if selected else node.orelse)
                    elif ast.unparse(node.test) == "torch.cuda.is_available()" and node.orelse:
                        add("alternative", "CUDA fallback branch requires review", evidence)
                        add("unresolved", "conditional backend", evidence)
                    elif any(isinstance(x, (ast.Import, ast.ImportFrom, ast.Call)) for x in ast.walk(node)):
                        add("unresolved", "conditional startup", evidence)
                        pair = same_transfer(node)
                        if pair:
                            key, left, right = pair
                            route = values.get(key)
                            if isinstance(route, Choice) and not route.explicit:
                                from .evidence_agent import writes
                                if len(writes(body, key)) == 1:
                                    add("automatic_route", ">".join(route.order), route.evidence,
                                        (*trace, evidence, extractor.evidence(left), extractor.evidence(right)))
                    continue
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if isinstance(node, ast.ClassDef):
                    walk(node.body)
                    continue
                if not isinstance(node, (ast.Expr, ast.Assign, ast.AnnAssign, ast.Return)):
                    if any(isinstance(x, (ast.Import, ast.ImportFrom, ast.Call)) for x in ast.walk(node)):
                        add("unresolved", "control flow", evidence)
                    continue
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            values[target.id] = device_value(node.value, evidence)
                        elif isinstance(target, ast.Attribute) and ast.unparse(target) == "self.device":
                            values["self.device"] = device_value(node.value, evidence)
                pending = [node]
                while pending:
                    call = pending.pop()
                    if isinstance(call, ast.Lambda):
                        continue
                    if isinstance(call, ast.IfExp) and automatic(call, evidence):
                        continue
                    if isinstance(call, (ast.IfExp, ast.BoolOp, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)):
                        add("unresolved", "conditional expression", evidence)
                        continue
                    pending.extend(ast.iter_child_nodes(call))
                    if not isinstance(call, ast.Call):
                        continue
                    location = extractor.evidence(call.lineno)
                    name = ast.unparse(call.func)
                    owner, _, method = name.rpartition(".")
                    if name in names and names[name][1]:
                        child, symbol = names[name]
                        default = None
                        if child != path and child in modules and (child, symbol) not in visited:
                            default = imported_device_default(tree, call, modules[child][0], symbol)
                        visit(child, symbol, trace=(*trace, location), device_defaults=default)
                    elif owner in names and names[owner][1] is None:
                        visit(names[owner][0], method, (*trace, location))
                    if name in {"__import__", "importlib.import_module", "exec", "eval"}:
                        add("unresolved", "dynamic startup", location)
                    if name == "torch.distributed.init_process_group":
                        add("unresolved", "distributed initialization", location)
                    if (name == "torch.cuda.set_device" and len(call.args) == 1
                            and isinstance(call.args[0], ast.Constant) and type(call.args[0].value) is int
                            and call.args[0].value >= 0):
                        backend("cuda", location)
                    if method == "cuda" or name == "torch.cuda.init":
                        backend("cuda", location)
                    if method == "add_argument" and call.args and isinstance(call.args[0], ast.Constant):
                        if call.args[0].value == "--device" and "device" not in selections:
                            default = next((kw.value for kw in call.keywords if kw.arg == "default"), None)
                            if isinstance(default, ast.Constant) and isinstance(default.value, str):
                                selections["device"] = default.value, location
                                if default.value == "cuda" and documents_cpu(call):
                                    cpu_overrides.append(location)
                    if name == "create_model" and len(call.args) == 1 and isinstance(call.args[0], ast.Name):
                        option = call.args[0].id
                        prior = [s for s in statements if s.lineno < node.lineno]
                        writes = [n for s in prior for n in ast.walk(s) if isinstance(n, ast.Attribute)
                                  and ast.unparse(n) == option + ".device" and isinstance(n.ctx, ast.Store)]
                        if len(writes) == 1:
                            setter = next((s for s in prior if isinstance(s, ast.Assign)
                                           and s.targets == writes), None)
                            if setter and not any(isinstance(n, ast.Name) and n.id == option
                                    and isinstance(n.ctx, ast.Store) for s in prior if s.lineno > setter.lineno
                                    for n in ast.walk(s)):
                                route = device_value(setter.value, extractor.evidence(setter.lineno))
                                if isinstance(route, Choice) and not route.explicit:
                                    add("automatic_route", ">".join(route.order), route.evidence, (*trace, location))
                    if name == "torch.load" and call.args:
                        source = call.args[0]
                        if isinstance(source, ast.Constant) and isinstance(source.value, str) and repo_path(source.value):
                            add("input", repo_path(source.value), location)
                        elif not any(item.option in {"--weights", "--model-path", "--checkpoint", "--checkpoint-path"}
                                     for item in stage.inputs):
                            add("unresolved", "checkpoint source", location)
                    device = next((kw.value for kw in call.keywords if kw.arg in {"device", "map_location"}), None)
                    if name == "torch.Generator" and len(call.args) == 1 and not call.keywords:
                        from .checkpoint_paths import unique_import
                        from .evidence_agent import writes
                        if (unique_import(tree, "torch", call.lineno, writes)
                                and not any(isinstance(n, ast.arg) and n.arg == "torch" for n in ast.walk(tree))):
                            device = call.args[0]
                    if call.args and method == "to":
                        device = call.args[0]
                    if call in cli_uses:
                        facts.append(cli_uses[call])
                    elif device is not None:
                        selection = device_value(device, extractor.evidence(device.lineno))
                        if isinstance(selection, Choice):
                            add("explicit_route" if selection.explicit else "automatic_route",
                                ">".join(selection.order), selection.evidence,
                                (*trace, *selection.trace, extractor.evidence(device.lineno)))
                        elif selection:
                            backend(*selection, trace=(*trace, extractor.evidence(device.lineno)))
                        else:
                            add("unresolved", "dynamic device", location)
                if isinstance(node, ast.Return):
                    break
        # A conditional save can produce an input. It does not prove the file exists.
        directories = [item.path for item in stage.outputs if item.option == "--save-dir"]
        if stage.kind == "training" and len(directories) == 1:
            for leaf, start, end in checkpoint_saves(body):
                path = str(PurePosixPath(directories[0]) / leaf)
                add("checkpoint_output", path, extractor.evidence(start, end))
        if function and path == entry and trace:
            functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
            fn = functions.get(function)
            if fn and fn.body is body:
                if stage.kind == "training" and not args:
                    batch = epoch_transfer(tree, fn, functions)
                    if batch:
                        use, chain = batch
                        backend("cuda", extractor.evidence(use), (*trace, *(extractor.evidence(n) for n in chain)))
                guard = cli_guard(tree, fn, trace[-1].line_start, args, selections.get("device"))
                if guard:
                    value, condition, use, lines = guard
                    used.add("device")
                    route_trace = (*trace, stage.evidence, *(extractor.evidence(n) for n in lines))
                    if value == "gpu":
                        backend("cuda", extractor.evidence(use), (*route_trace, extractor.evidence(condition)))
                    else:
                        add("guarded_route", "cpu", extractor.evidence(condition), route_trace)
                if isinstance(body[-1], ast.If):
                    shared = common_return(body[-1])
                    if shared and shared[0] in functions:
                        target, sites = shared
                        transfer = guarded_transfer(functions[target].body)
                        if transfer:
                            flag, uses = transfer
                            add("guarded_route", "conditional", extractor.evidence(flag),
                                (*trace, *(extractor.evidence(n) for n in sites + uses)))
        walk(body)
        if path == entry and not function and stage.discovery == "model_candidate" and stage.kind == "inference":
            from .entry_agent import predictor_setup
            setup = predictor_setup(tree)
            if setup and setup.lineno == stage.evidence.line_start:
                add("unresolved", "Cog host setup → predict", stage.evidence)
                values.clear()
                walk(setup.body)
            elif stage.evidence.text.strip().startswith("def "):
                route = library_loader(profile, path, read(path), read)
                if route and route.evidence.line_start == stage.evidence.line_start:
                    facts.append(route)
                    add("unresolved", "library export", route.evidence, route.trace)

    try:
        visit(entry)
        if not args and entry in modules and stage.kind == "inference":
            from .checkpoint_paths import rooted_weights, state_dict_input
            tree, extractor = modules[entry]
            if stage.discovery != "model_candidate" or stage.evidence.text.strip().startswith("if __name__"):
                checkpoint = state_dict_input(tree, extractor)
                if checkpoint:
                    facts.append(checkpoint)
                    add("unresolved", "checkpoint resolver", checkpoint.evidence, checkpoint.trace)
            default = rooted_weights(tree, extractor, entry)
            if default:
                facts.append(default)
    except (SyntaxError, RecursionError, ValueError):
        add("unresolved", "unsupported Python source", stage.evidence)
    if "config" in selections and "config" not in used:
        add("unresolved", "config usage", selections["config"][1])
    if "--device" in [arg.partition("=")[0] for arg in args] and "device" not in used:
        add("unresolved", "device option usage", stage.evidence)
    return facts
