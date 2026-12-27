"""Resolve a literal JSON binding on the selected startup path, read-only."""
import ast
import json
from pathlib import PurePosixPath
import re

from .checkpoint_paths import main_body, unique_import
from .extract import Extractor
from .models import StartupFact
from .stage_analyzer import repo_path


def config_binding(tree, stage, fact, writes):
    """Require a single assignment and direct use in the same straight-line scope."""
    if fact.value not in ("checkpoint source", "dynamic device"):
        return
    if stage.command and PurePosixPath(stage.evidence.path).parent != PurePosixPath("."):
        return
    line = fact.evidence.line_start
    if not unique_import(tree, "json", line, writes) or writes(tree.body, "open"):
        return
    if fact.value == "checkpoint source" and not unique_import(tree, "torch", line, writes):
        return
    scopes = [list(main_body(tree))]
    scopes.extend(n.body for n in tree.body if isinstance(n, ast.FunctionDef)
                  and not n.decorator_list and not ast.unparse(n.args))
    for body in scopes:
        for index, use in enumerate(body):
            if use.lineno != line or not isinstance(use, (ast.Expr, ast.Assign)):
                continue
            call = use.value
            if (not isinstance(call, ast.Call) or not call.args
                    or sum(isinstance(n, ast.Call) for n in ast.walk(use)) != 1):
                return
            if fact.value == "checkpoint source":
                if ast.unparse(call.func) != "torch.load":
                    return
            elif not (isinstance(call.func, ast.Attribute) and call.func.attr == "to"):
                return
            arg = call.args[0]
            if not (isinstance(arg, ast.Subscript) and isinstance(arg.value, ast.Name)
                    and isinstance(arg.slice, ast.Constant) and isinstance(arg.slice.value, str)
                    and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9-]{0,63}", arg.slice.value)):
                return
            name = arg.value.id
            before = body[:index]
            bound = writes(before, name)
            if len(bound) != 1:
                return
            init = next((s for s in before if isinstance(s, ast.Assign) and s.targets == bound), None)
            context = None
            if init is None:
                init = next((s for s in before if isinstance(s, ast.With) and len(s.items) == 1
                             and len(s.body) == 1 and isinstance(s.body[0], ast.Assign)
                             and s.body[0].targets == bound), None)
                if not init:
                    return
                context = init.items[0]
            load = init.body[0].value if context else init.value
            if (not isinstance(load, ast.Call) or ast.unparse(load.func) != "json.load"
                    or len(load.args) != 1 or load.keywords):
                return
            stream = load.args[0]
            if context:
                if (not isinstance(context.optional_vars, ast.Name) or not isinstance(stream, ast.Name)
                        or context.optional_vars.id != stream.id):
                    return
                stream = context.context_expr
            if (not isinstance(stream, ast.Call) or ast.unparse(stream.func) != "open"
                    or len(stream.args) not in (1, 2) or not isinstance(stream.args[0], ast.Constant)
                    or (len(stream.args) == 2 and ast.unparse(stream.args[1]) not in ("'r'", "'rt'"))
                    or any(k.arg != "encoding" or ast.unparse(k.value) != "'utf-8'" for k in stream.keywords)):
                return
            path = stream.args[0].value
            if not isinstance(path, str) or not path.endswith(".json") or repo_path(path) != path:
                return
            # A prior read of another key is allowed. Aliasing, mutation or passing
            # the entire mapping to an unknown function invalidates the proof.
            for stmt in before[before.index(init)+1:]:
                reads = {n.value for n in ast.walk(stmt) if isinstance(n, ast.Subscript)
                         and isinstance(n.ctx, ast.Load) and isinstance(n.slice, ast.Constant)}
                if any(isinstance(n, ast.Name) and n.id == name and n not in reads for n in ast.walk(stmt)):
                    return
            return path, arg.slice.value, init


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def resolve_config(profile, binding, fact, extractor, read):
    path, key, init = binding
    text = read(path)
    if not text:
        return
    try:
        obj = json.loads(text, object_pairs_hook=unique_object)
        if not isinstance(obj, dict) or not isinstance(obj.get(key), str):
            return
        value = obj[key]
        # Use source positions only. No Python expressions are evaluated.
        mapping = ast.parse(text.strip(), mode="eval").body
        if not isinstance(mapping, ast.Dict):
            return
        matches = [k for k in mapping.keys if isinstance(k, ast.Constant) and k.value == key]
        if len(matches) != 1:
            return
        start = matches[0]
        end = mapping.values[mapping.keys.index(start)]
        offset = text[:len(text)-len(text.lstrip())].count("\n")
        span = ast.Constant(value=None, lineno=start.lineno, col_offset=start.col_offset,
                            end_lineno=end.end_lineno, end_col_offset=end.end_col_offset)
        excerpt = ast.get_source_segment(text.strip(), span)
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        return
    if fact.value == "dynamic device":
        if not re.fullmatch(r"(cuda|mps)(?::[0-9]+)?", value):
            return
        kind, resolved = "backend", value.partition(":")[0]
    else:
        if not re.fullmatch(r"[\w./ -]+", value) or value.endswith("/") or not repo_path(value):
            return
        kind, resolved = "input", repo_path(value)
    evidence = Extractor(profile, path, text).evidence(start.lineno + offset, end.end_lineno + offset)
    evidence.text = excerpt
    return StartupFact(kind=kind, value=resolved, evidence=evidence,
                       trace=[extractor.evidence(init.lineno, init.end_lineno), fact.evidence])
