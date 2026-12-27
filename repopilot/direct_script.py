"""Static hints for README commands that invoke a Python file directly."""
import ast

from .checkpoint_paths import unique_import
from .decision_log import event
from .evidence_agent import writes
from .extract import Extractor


def possible_calls(body):
    """Look only at assigned calls, including possible branches, not nested definitions."""
    for stmt in body:
        if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
            break
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
            yield stmt.value
        elif isinstance(stmt, (ast.If, ast.While)):
            if not isinstance(stmt.test, ast.Constant) or stmt.test.value:
                yield from possible_calls(stmt.body)
            if isinstance(stmt, ast.If) and (not isinstance(stmt.test, ast.Constant) or not stmt.test.value):
                yield from possible_calls(stmt.orelse)
        elif isinstance(stmt, ast.For):
            yield from possible_calls(stmt.body)


def inference_evidence(tree):
    guards = [s for s in tree.body if isinstance(s, ast.If) and ast.unparse(s.test) == "__name__ == '__main__'"]
    if len(guards) != 1:
        return
    guard, = guards
    switches = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                and ast.unparse(n.func) == 'torch.set_grad_enabled']
    if len(switches) != 1:
        return
    switch, = switches
    if not (unique_import(tree, 'torch', switch.lineno, writes)
            and ast.unparse(switch) == 'torch.set_grad_enabled(False)'
            and any(isinstance(s, ast.Expr) and s.value is switch for s in tree.body[:tree.body.index(guard)])):
        return
    body = guard.body
    for i, stmt in enumerate(body):
        if isinstance(stmt, ast.Raise):
            break
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name) and isinstance(stmt.value, ast.Call)):
            continue
        call = stmt.value
        if isinstance(call.func, ast.Attribute) and call.func.attr == 'to':
            call = call.func.value
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and call.func.attr == 'eval' and not call.args and not call.keywords
                and isinstance(call.func.value, ast.Call)):
            continue
        name = stmt.targets[0].id
        if writes(tree.body, name) != stmt.targets or any(
                isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr in {'train', 'backward', 'step', 'enable_grad'}
                for n in ast.walk(guard)):
            continue
        for use in possible_calls(body[i+1:]):
            if isinstance(use.func, ast.Name) and use.func.id == name and (use.args or use.keywords):
                return switch, stmt, use


def inspect_direct(profile, path, source, doc):
    try:
        proof = inference_evidence(ast.parse(source))
    except (SyntaxError, ValueError, RecursionError):
        return
    if not proof:
        return
    ex = Extractor(profile, path, source)
    ex.add('entrypoint', 'inference', proof[-1].lineno, scope='direct_role')
    profile.tool_events.append(event('核对直接启动脚本',
        f'{path} 关闭梯度并调用处于评估模式的对象，作为推理候选。参数、分支和启动权限未验证。',
        doc, *(ex.evidence(n.lineno) for n in proof)))
