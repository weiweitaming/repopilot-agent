"""Corroborate a training script with a sibling module and an invoked optimizer loop."""
import ast
from pathlib import PurePosixPath

from .dispatch_review import function, shadows
from .entry_compare import invoked
from .evidence_agent import writes
from .extract import Extractor
from .parameter_binding import supplied
from .stage_analyzer import script_subtasks


def loop_calls(body):
    """Only direct statements in a for-loop, never a conditional or nested definition."""
    for stmt in before_exit(body):
        if isinstance(stmt, ast.For):
            if ast.unparse(stmt.iter) in {'range(0)', '[]', '()'}:
                continue
            yield stmt, [s.value for s in before_exit(stmt.body)
                         if isinstance(s, (ast.Expr, ast.Assign)) and isinstance(s.value, ast.Call)]


def before_exit(body):
    for stmt in body:
        if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
            break
        yield stmt


def optimizer_loop(fn, params):
    if not {'model', 'optimizer'} <= params.keys():
        return
    if any(writes(fn.body, key) for key in ('model', 'optimizer')):
        return
    if any(isinstance(node, ast.Call) and ast.unparse(node.func) == 'model.eval'
           for node in ast.walk(fn)):
        return
    mode = None
    for stmt in before_exit(fn.body):
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call = stmt.value
            if ast.unparse(call.func) in {'model.train', 'model.eval'}:
                mode = call if ast.unparse(call) in {'model.train()', 'model.train(True)'} else None
        if not mode or not isinstance(stmt, ast.For):
            continue
        for _, calls in loop_calls([stmt]):
            zero = backward = None
            for call in calls:
                method = ast.unparse(call.func)
                if method == 'optimizer.zero_grad':
                    zero, backward = call, None
                elif zero and method.endswith('.backward'):
                    backward = call
                elif backward and method == 'optimizer.step':
                    return mode, zero, backward, call
                elif (zero and method == 'loss_scaler' and 'loss_scaler' in params
                      and not writes(fn.body, 'loss_scaler') and len(call.args) >= 2
                      and ast.unparse(call.args[1]) == 'optimizer'):
                    return mode, zero, call


def review(profile, path, wanted, sources, read):
    """A possible training path for static assessment, not evidence of a successful step."""
    source = read(path)
    if not source:
        return
    try:
        tree = ast.parse(source)
        starts = [(fn, call) for fn, call in invoked(tree) if any(loop_calls(fn.body))]
        if len(starts) != 1:
            return
        main, launch = starts[0]
        matches = []
        for loop, calls in loop_calls(main.body):
            for call in calls:
                if not isinstance(call.func, ast.Name):
                    continue
                name = call.func.id
                if shadows(main, name) or len(writes(tree.body, name)) != 1:
                    continue
                for imp in tree.body:
                    if (not isinstance(imp, ast.ImportFrom) or imp.level or not imp.module
                            or '.' in imp.module or imp.lineno >= launch.lineno):
                        continue
                    for alias in imp.names:
                        if (alias.asname or alias.name) == name and script_subtasks(imp.module):
                            matches.append((loop, call, imp, alias.name))
        if len(matches) != 1:
            return
        loop, call, imp, target = matches[0]
        if script_subtasks(imp.module) != wanted:
            return
        sibling = PurePosixPath(path).parent / imp.module
        module = str(sibling) + '.py'
        if (module not in sources or str(sibling / '__init__.py') in sources
                or (sibling.parent.parts and imp.module + '/__init__.py' in sources)
                or (sibling.parent.parts and imp.module + '.py' in sources)):
            return
        content = read(module)
        if not content:
            return
        fn = function(ast.parse(content), target)
        params = supplied(fn, call) if fn else None
        proof = optimizer_loop(fn, params) if params else None
        if not proof:
            return
        entry = Extractor(profile, path, source)
        engine = Extractor(profile, module, content)
        return [entry.evidence(n.lineno) for n in (launch, imp, loop, call)] + [
            engine.evidence(n.lineno) for n in (fn, *proof)]
    except (SyntaxError, ValueError, RecursionError):
        return


def verify_candidate(profile, wanted, sources, read):
    from .decision_log import event
    from .stage_analyzer import find_stages

    stages = [s for s in find_stages(profile)[0] if s.kind == 'training']
    roles = [script_subtasks(PurePosixPath(s.entrypoint).stem) for s in stages]
    if any(len(role) != 1 for role in roles) or roles.count(wanted) != 1:
        return
    chosen = stages[roles.index(wanted)]
    if (chosen.discovery != 'script_entrypoint' or not chosen.stage_id.startswith('script:')
            or profile.reviewed_stage_id not in (None, chosen.stage_id)):
        return
    refs = review(profile, chosen.entrypoint, wanted, sources, read)
    if refs:
        profile.training_review = event('核对训练子任务',
            f'{chosen.entrypoint} 调用了 {refs[-1].path} 的训练循环，入口和模块均指向{next(iter(wanted))}。仅静态核对，参数与启动未验证。',
            *refs, stage_id=chosen.stage_id)
