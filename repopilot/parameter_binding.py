"""Bind syntax nodes using Python call semantics without importing target code."""
import ast
from inspect import Parameter, Signature


def defaults(fn):
    args = fn.args
    positional = args.posonlyargs + args.args
    values = dict(zip(reversed([p.arg for p in positional]), reversed(args.defaults)))
    values.update((p.arg, v) for p, v in zip(args.kwonlyargs, args.kw_defaults) if v is not None)
    return values


def supplied(fn, call):
    """Return supplied argument nodes only. None means the call is ambiguous or invalid."""
    if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
        return None
    keywords = {k.arg: k.value for k in call.keywords}
    if len(keywords) != len(call.keywords):
        return None
    args = fn.args
    values = defaults(fn)
    params = []
    try:
        for group, kind in (
            (args.posonlyargs, Parameter.POSITIONAL_ONLY),
            (args.args, Parameter.POSITIONAL_OR_KEYWORD),
            ([args.vararg] if args.vararg else [], Parameter.VAR_POSITIONAL),
            (args.kwonlyargs, Parameter.KEYWORD_ONLY),
            ([args.kwarg] if args.kwarg else [], Parameter.VAR_KEYWORD),
        ):
            for p in group:
                params.append(Parameter(p.arg, kind, default=values.get(p.arg, Parameter.empty)))
        return Signature(params).bind(*call.args, **keywords).arguments
    except (TypeError, ValueError):
        return None


def transfer_parameter(call):
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "to"):
        return
    if any(k.arg is None for k in call.keywords):
        return
    devices = [k.value for k in call.keywords if k.arg == "device"]
    if call.args:
        devices.append(call.args[0])
    if len(devices) == 1 and isinstance(devices[0], ast.Name):
        return devices[0].id
