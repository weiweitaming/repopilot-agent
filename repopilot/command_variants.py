"""Bounded common-script checks. Never choose one set of variant parameters."""
import ast
import re

from .cli_forwarding import direct, target
from .stage_analyzer import parse_command


def common_script(stages, goal, source):
    try:
        tree = ast.parse(source or '')
        commands = [parse_command(s.command) for s in stages]
        if not all(commands) or any(s.inputs or s.outputs for s in stages):
            return
        groups = [args for _, args in commands]
        if goal == 'training':
            return resume_variants(tree, groups) or training_loop(tree, groups)
        if goal == 'inference':
            return network_variants(tree, groups)
    except (SyntaxError, ValueError, RecursionError):
        return


def resume_variants(tree, groups):
    if [] not in groups or not any(groups):
        return
    for args in groups:
        if args and (args.count('--resume') != 1 or any(
                arg != '--resume' and not re.fullmatch(r'--lr=[0-9]+(?:[.][0-9]+)?', arg) for arg in args)):
            return
    parser = flag = namespace = branch = None
    for stmt in tree.body:
        if isinstance(stmt, (ast.Assign, ast.Expr)) and isinstance(stmt.value, ast.Call):
            call = stmt.value
            name = ast.unparse(call.func)
            if name == 'argparse.ArgumentParser' and target(stmt):
                parser = target(stmt)
            elif parser and name == parser + '.add_argument' and call.args and ast.unparse(call.args[0]) == "'--resume'":
                opts = {k.arg: ast.unparse(k.value) for k in call.keywords}
                if set(opts) <= {'help', 'action'} and opts.get('action') == "'store_true'":
                    flag = stmt
            elif flag and ast.unparse(call) == parser + '.parse_args()':
                namespace = target(stmt)
        elif namespace and isinstance(stmt, ast.If) and ast.unparse(stmt.test) == namespace + '.resume':
            if any(ast.unparse(c.func) == 'torch.load' for _, c in direct(stmt.body)):
                branch = stmt
        elif branch and isinstance(stmt, ast.For):
            if any(ast.unparse(c.func) == 'train' for _, c in direct(stmt.body)):
                return flag.lineno, branch.lineno, stmt.lineno


def network_variants(tree, groups):
    for args in groups:
        if (not args or not all(re.fullmatch(r'--[\w-]+=.+', arg) for arg in args)
                or len({a.partition('=')[0] for a in args}) != len(args)):
            return
        opts = dict(a.split('=', 1) for a in args)
        if set(opts) - {'--network', '--seeds', '--outdir', '--class', '--trunc'}:
            return
        if not re.fullmatch(r'https://[^/]+/.+', opts.get('--network', '')) or '--seeds' not in opts:
            return
    for guard in tree.body:
        if not isinstance(guard, ast.If) or ast.unparse(guard.test) != "__name__ == '__main__'":
            continue
        for _, invoke in direct(guard.body):
            funcs = [s for s in tree.body if isinstance(s, ast.FunctionDef)
                     and ast.unparse(invoke.func) == s.name and not s.decorator_list]
            if len(funcs) != 1:
                continue
            parser = flag = None
            for stmt, call in direct(funcs[0].body):
                name = ast.unparse(call.func)
                if name == 'argparse.ArgumentParser':
                    parser = target(stmt)
                elif parser and name == parser + '.add_argument' and call.args and ast.unparse(call.args[0]) == "'--network'":
                    if any(k.arg == 'required' and ast.unparse(k.value) == 'True' for k in call.keywords):
                        flag = stmt
                elif flag and ast.unparse(call) == parser + '.parse_args()':
                    return guard.lineno, flag.lineno, stmt.lineno


def training_loop(tree, groups):
    """Review only the shared script when training examples vary data or hyperparameters."""
    from .dispatch_review import direct as reachable, function
    from .parameter_binding import supplied

    options = {'--model', '--dataset', '--data_root', '--batch_size', '--lr', '--epochs',
               '--crop_size', '--output_stride', '--year', '--vis_port', '--gpu_id'}
    models = set()
    gpu_ids = set()
    for args in groups:
        tokens = iter(args)
        values = {}
        for token in tokens:
            key, eq, value = token.partition('=')
            if key in {'--crop_val', '--enable_vis'} and not eq:
                continue
            if key not in options or key in values:
                return
            value = value if eq else next(tokens, None)
            if not value or value.startswith('-'):
                return
            values[key] = value
        models.add(values.get('--model'))
        gpu_ids.add(values.get('--gpu_id'))
    if len(models) != 1 or None in models or len(gpu_ids) != 1:
        return
    gpu = gpu_ids.pop()
    if gpu is not None and not gpu.isdigit():
        return
    for guard in tree.body:
        if not isinstance(guard, ast.If) or ast.unparse(guard.test) != "__name__ == '__main__'":
            continue
        for _, invoke in reachable(guard.body):
            if not isinstance(invoke.func, ast.Name):
                continue
            fn = function(tree, invoke.func.id)
            if not fn or fn.lineno >= guard.lineno or supplied(fn, invoke) is None:
                continue
            for loop in fn.body:
                if isinstance(loop, (ast.Return, ast.Raise)):
                    break
                if not isinstance(loop, ast.While) or ast.unparse(loop.test) != 'True':
                    continue
                for batch in loop.body:
                    if not isinstance(batch, ast.For):
                        continue
                    back = None
                    for _, call in reachable(batch.body):
                        if ast.unparse(call.func).endswith('.backward'):
                            back = call
                        elif back and ast.unparse(call.func).endswith('.step'):
                            return guard.lineno, invoke.lineno, loop.lineno, back.lineno, call.lineno
