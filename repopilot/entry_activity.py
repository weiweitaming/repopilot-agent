"""Collect task clues from a main guard and directly called local functions."""
import ast


def calls_in(node):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
        return
    if isinstance(node, ast.If) and isinstance(node.test, ast.Constant):
        yield from block(node.body if node.test.value else node.orelse)
        return
    if isinstance(node, ast.While) and isinstance(node.test, ast.Constant) and not node.test.value:
        yield from block(node.orelse)
        return
    if isinstance(node, ast.Call):
        yield node
    for field, value in ast.iter_fields(node):
        if isinstance(value, list) and value and isinstance(value[0], ast.stmt):
            yield from block(value)
        elif isinstance(value, list):
            for child in value:
                if isinstance(child, ast.AST):
                    yield from calls_in(child)
        elif isinstance(value, ast.AST):
            yield from calls_in(value)


def block(body):
    for stmt in body:
        yield from calls_in(stmt)
        if isinstance(stmt, (ast.Return, ast.Raise, ast.Continue, ast.Break)):
            break


def activity(tree, goal):
    guards = [n for n in tree.body if isinstance(n, ast.If)
              and ast.unparse(n.test) == "__name__ == '__main__'"]
    if not guards and goal == 'training':
        from .training_evidence import updates
        proof = updates(tree.body)
        if proof:
            return {ast.unparse(node.value.func): node.lineno for node in proof}, None
    if len(guards) != 1:
        return {}, None
    functions = {s.name:s for s in tree.body if isinstance(s, ast.FunctionDef)}
    pending = [guards[0]]
    names, callbacks = {}, []
    input_file = None
    while pending:
        for call in block(pending.pop().body):
            fn = ast.unparse(call.func)
            names.setdefault(fn, call.lineno)
            if (fn == 'open' and len(call.args) >= 2 and isinstance(call.args[1], ast.Constant)
                    and call.args[1].value in ('r', 'rb')):
                input_file = input_file or call.lineno
            for kw in call.keywords:
                if kw.arg in {'func', 'fn', 'callback', 'target'} and isinstance(kw.value, (ast.Name, ast.Attribute)):
                    callbacks.append((fn, kw.arg, ast.unparse(kw.value), call.lineno))
            if fn in functions:
                pending.append(functions.pop(fn))
    training = {'train', 'train_one_epoch', 'fit', 'backward', 'apply_gradients',
                'optimizer.step', 'agent.update', 'train_step'}
    inference = {'predict', 'predict_proba', 'forward', 'generate', 'inference', 'infer',
                 'run_on_image', 'run_on_video', 'load_state_dict', 'from_pretrained', 'eval',
                 'model', 'net', 'predictor', 'pipeline'}
    def matches(fn, verbs):
        return fn in verbs or fn.rsplit('.', 1)[-1] in verbs
    clues = {fn:line for fn,line in names.items()
             if matches(fn, training if goal == 'training' else inference)}
    for fn, slot, target, line in callbacks:
        if matches(target, training if goal == 'training' else inference):
            clues.setdefault(f'{fn}({slot}={target})', line)
    if clues:
        return clues, None
    if goal == 'inference' and 'json.load' in names:
        for name in names:
            if name.rsplit('.', 1)[-1].startswith(('draw_', 'plot_', 'visualize_')):
                return {'json.load': names['json.load'], name: names[name]}, '发现 JSON 读取与绘图，缺少模型推理调用依据'
    if goal == 'training' and input_file and input_file < names.get('json.dump', 0):
        return {'open': input_file, 'json.dump': names['json.dump']}, '发现文件读取与 JSON 导出，缺少训练更新依据'
    if goal == 'training' and 'h5py.File' in names and 'torch.save' in names:
        return {n:names[n] for n in ('h5py.File','torch.save')}, '发现数据读取与保存，缺少训练更新依据'
    return {}, None
