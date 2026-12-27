"""Static training evidence shared by module loops and documented CLI templates."""
import ast
import re


def training_mode(args):
    """Reject test modes and conflicting switches when considering a training role."""
    tokens = args[:args.index('--')] if '--' in args else args
    modes = []
    for i, token in enumerate(tokens):
        key, sep, value = token.partition('=')
        if key == '--mode':
            modes.append(value if sep else (tokens[i+1] if i+1<len(tokens) else ''))
    return len(modes) <= 1 and not any(m.lower() in {
        '', 'test', 'predict', 'eval', 'evaluate', 'evaluation', 'infer', 'inference'
    } for m in modes)


def template_target(command):
    """Extract only a literal script path. No variable values enter command parsing."""
    parts = command.split()
    if len(parts) < 4 or not re.fullmatch(r'python(?:3(?:\.\d+)?)?', parts[0]):
        return
    if not re.fullmatch(r'[\w./-]+\.py', parts[1]) or parts[1].startswith(('/', '-')) or '..' in parts[1].split('/'):
        return
    args = parts[2:]
    if (args.count('--do_train') != 1 or '--' in args or '--help' in args or '-h' in args
            or '--eval-only' in args or not training_mode(args) or not any('$' in a for a in args)):
        return
    if all(re.fullmatch(r'[\w./-]+|\$[A-Za-z_]\w*|\$\{[A-Za-z_]\w*\}', a) for a in args):
        return parts[1].removeprefix('./')


def assignment(s):
    if (isinstance(s, ast.Assign) and len(s.targets)==1 and isinstance(s.targets[0], ast.Name)
            and isinstance(s.value, ast.Call)):
        return s.targets[0].id, ast.unparse(s.value.func)
    return None, None


def updates(body, optimizers=None, loop=False):
    """Require a backward call followed by a known optimizer step in the same loop."""
    optimizers = dict(optimizers or {})
    backward = None
    for s in body:
        if isinstance(s, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
            break
        name, fn = assignment(s)
        if name and fn.rsplit('.',1)[-1] in {'Adam', 'AdamW', 'SGD', 'RMSprop', 'Adagrad'}:
            optimizers[name] = s
            continue
        if isinstance(s, ast.For) and ast.unparse(s.iter) not in ('range(0)', '[]', '()'):
            proof = updates(s.body, optimizers, True)
            if proof:
                return proof
        if loop and isinstance(s, ast.Expr) and isinstance(s.value, ast.Call):
            method = ast.unparse(s.value.func)
            if method.endswith('.backward'):
                backward = s
            elif backward and method.endswith('.step') and method[:-5] in optimizers:
                return optimizers[method[:-5]], backward, s
        if loop and backward and isinstance(s, ast.If) and not isinstance(s.test, ast.Constant):
            first = s.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Call):
                method = ast.unparse(first.value.func)
                if method.endswith('.step') and method[:-5] in optimizers:
                    return optimizers[method[:-5]], backward, first
        for n in ast.walk(s):
            if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
                optimizers.pop(n.id, None)


def template_proof(source):
    try:
        tree = ast.parse(source)
        guards = [n for n in tree.body if isinstance(n, ast.If) and ast.unparse(n.test)=="__name__ == '__main__'"]
        if len(guards)!=1:
            return
        for stmt in guards[0].body:
            if isinstance(stmt, ast.Raise):
                break
            if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                    and isinstance(stmt.value.func, ast.Name)):
                continue
            owners = [f for f in tree.body if isinstance(f, ast.FunctionDef)
                      and f.name == stmt.value.func.id and f.lineno < stmt.lineno and not f.decorator_list]
            if len(owners)==1:
                proof = flag_proof(owners[0].body)
                if proof:
                    return (stmt,*proof)
    except (SyntaxError, ValueError, RecursionError):
        return


def flag_proof(body):
    parser = flag = ns = None
    for s in body:
        if isinstance(s,(ast.Return, ast.Raise)):
            break
        name, fn = assignment(s)
        if fn=='argparse.ArgumentParser':
            parser, flag, ns = name, None, None
        elif parser and isinstance(s,ast.Expr) and isinstance(s.value,ast.Call):
            call = s.value
            if ast.unparse(call.func)==parser+'.add_argument' and any(
                    isinstance(a,ast.Constant) and a.value=='--do_train' for a in call.args):
                kw = {k.arg:k.value for k in call.keywords}
                if ('dest' not in kw and None not in kw and isinstance(kw.get('action'),ast.Constant)
                        and kw['action'].value=='store_true'):
                    flag = s
        elif flag and fn==parser+'.parse_args' and not s.value.args and not s.value.keywords:
            ns = name
        elif ns and isinstance(s,ast.If) and ast.unparse(s.test)==ns+'.do_train':
            proof = updates(s.body)
            if proof:
                return flag,s,*proof
        elif parser and any(isinstance(n,ast.Name) and n.id in (parser,ns)
                            and not isinstance(n.ctx,ast.Load) for n in ast.walk(s)):
            return


def directory_example(previous, command):
    """Recognize adjacent literal examples without changing the process directory."""
    cd = re.fullmatch(r'(?:[$>]\s*)?cd\s+([\w./-]+)', previous.strip())
    run = re.fullmatch(r'(?:[$>]\s*)?python(?:3(?:\.\d+)?)?\s+(?:\./)?([\w.-]+\.py)', command)
    if cd and run and not cd[1].startswith(('/', '-')) and '..' not in cd[1].split('/'):
        return cd[1].rstrip('/') + '/' + run[1]


def module_proof(source):
    try:
        return updates(ast.parse(source).body)
    except (SyntaxError, ValueError, RecursionError):
        return


def nested_update(source):
    """Possible path from a main guard to a local loop, including conditional calls."""
    from .entry_compare import invoked
    from .dispatch_review import function
    from .parameter_binding import supplied

    def calls(body):
        for stmt in body:
            if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                break
            if isinstance(stmt, (ast.Assign, ast.Expr)) and isinstance(stmt.value, ast.Call):
                if isinstance(stmt.value.func, ast.Name):
                    yield stmt.value
            elif isinstance(stmt, ast.For):
                yield from calls(stmt.body)
            elif isinstance(stmt, ast.If):
                if isinstance(stmt.test, ast.Constant):
                    yield from calls(stmt.body if stmt.test.value else stmt.orelse)
                else:
                    yield from calls(stmt.body)
                    yield from calls(stmt.orelse)

    try:
        tree = ast.parse(source)
        for entry, launch in invoked(tree):
            for call in calls(entry.body):
                child = function(tree, call.func.id)
                if not child or child is entry or supplied(child, call) is None:
                    continue
                params = {arg.arg: arg for arg in child.args.args if arg.arg in {'optimizer', 'optim', 'opt'}}
                proof = updates(child.body, params)
                if proof:
                    return [launch.lineno, call.lineno, proof[1].lineno, proof[2].lineno]
    except (SyntaxError, ValueError, RecursionError):
        return None


def template_branch(source):
    """Bounded candidate evidence, including conditional branches, never an execution proof."""
    from .dispatch_review import function

    def statements(body):
        for stmt in body:
            if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                break
            if isinstance(stmt, (ast.Assign, ast.Expr)) and isinstance(stmt.value, ast.Call):
                yield stmt.value
            elif isinstance(stmt, ast.If):
                if isinstance(stmt.test, ast.Constant):
                    yield from statements(stmt.body if stmt.test.value else stmt.orelse)
                else:
                    if ast.unparse(stmt.test).lower().endswith('.train.enable'):
                        for item in stmt.body:
                            if isinstance(item, ast.Expr) and isinstance(item.value, ast.Call) and any(
                                    kw.arg == 'func' and isinstance(kw.value, ast.Name) and kw.value.id == 'train'
                                    for kw in item.value.keywords):
                                yield stmt
                    yield from statements(stmt.body)
                    yield from statements(stmt.orelse)
            elif isinstance(stmt, (ast.For, ast.With, ast.Try)):
                yield from statements(stmt.body)

    try:
        tree = ast.parse(source)
        guards = [s for s in tree.body if isinstance(s, ast.If) and ast.unparse(s.test) == "__name__ == '__main__'"]
        if len(guards) != 1:
            return
        queue = [(guards[0], [])]
        seen = set()
        for block, trace in queue:
            backward = None
            for node in statements(block.body):
                if isinstance(node, ast.If):
                    return trace + [node.lineno]
                if isinstance(node.func, ast.Attribute):
                    if node.func.attr == 'backward':
                        backward = node.lineno
                    elif (backward and node.func.attr == 'step' and isinstance(node.func.value, ast.Name)
                          and node.func.value.id.strip('_') in {'optimizer', 'optim', 'opt'}):
                        return trace + [backward, node.lineno]
                elif isinstance(node.func, ast.Name) and len(trace) < 2 and len(seen) < 24:
                    fn = function(tree, node.func.id)
                    if fn and fn not in seen:
                        seen.add(fn)
                        queue.append((fn, trace + [node.lineno]))
    except (SyntaxError, ValueError, RecursionError):
        return None
