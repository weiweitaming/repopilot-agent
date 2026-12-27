"""Bounded comparison of distinct scripts already present in the stage graph."""
import ast
from http.client import HTTPException
import re

from .checkpoint_paths import unique_import
from .decision_log import event
from .dispatch_review import function
from .evidence_agent import writes
from .extract import Extractor
from .parameter_binding import supplied


def entry_focus(text, goal):
    """Pass only supported positive distinctions to the entry model."""
    text = re.sub(r'\s+', '', text or '').lower()
    if re.search('不|非|别|无需|避免|跳过|或者|还是|同时', text):
        return None
    if goal == 'evaluation' and '线性分类' in text and '半监督' not in text:
        return 'linear_eval'
    if goal == 'inference' and ('人脸' in text or '--face' in text) and ('音频' in text or '--audio' in text):
        return 'face_audio'


def statements(body):
    for stmt in body:
        if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
            break
        if isinstance(stmt, (ast.Assign, ast.Expr)):
            yield stmt
        elif isinstance(stmt, (ast.For, ast.With)) or (
                isinstance(stmt, ast.While) and ast.unparse(stmt.test) == 'True'):
            yield from statements(stmt.body)


def invoked(tree):
    guards = [s for s in tree.body if isinstance(s, ast.If) and ast.unparse(s.test) == "__name__ == '__main__'"]
    if len(guards) != 1:
        return
    for stmt in statements(guards[0].body):
        call = stmt.value
        if not isinstance(call, ast.Call):
            continue
        fire = (ast.unparse(call.func) == 'fire.Fire' and len(call.args) == 1
                and unique_import(tree, 'fire', stmt.lineno, writes))
        ref = call.args[0] if fire else call.func
        if not isinstance(ref, ast.Name):
            continue
        fn = function(tree, ref.id)
        if fn and fn.lineno < stmt.lineno and (fire or supplied(fn, call) is not None):
            yield fn, call


def training(tree, fn, calls):
    back = None
    for c in calls:
        if ast.unparse(c.func).endswith('.backward'):
            back = c
        elif back and ast.unparse(c.func).endswith('.step'):
            return 'training', [back, c]
    if not unique_import(tree, 'lmdb', fn.lineno, writes):
        return
    db = next((c for c in calls if ast.unparse(c.func) == 'lmdb.open'), None)
    if not db:
        return
    for c in calls:
        child = function(tree, c.func.id) if isinstance(c.func, ast.Name) else None
        nested = [n.value for n in statements(child.body) if isinstance(n.value, ast.Call)] if child else [c]
        for put in nested:
            if ast.unparse(put.func).endswith('.put'):
                return 'dataset preparation', [db, c, put]


def direct_reads(expr):
    if isinstance(expr, ast.Attribute) and isinstance(expr.ctx, ast.Load):
        yield expr
    if isinstance(expr, (ast.Attribute, ast.Call, ast.keyword, ast.UnaryOp, ast.Compare, ast.BinOp, ast.Subscript)):
        for child in ast.iter_child_nodes(expr):
            yield from direct_reads(child)


def cli_inputs(tree, fn, inputs):
    if not unique_import(tree, 'argparse', fn.lineno, writes):
        return
    parser = namespace = None
    flags = {}
    for stmt in tree.body:
        if not isinstance(stmt, (ast.Assign, ast.Expr)) or not isinstance(stmt.value, ast.Call):
            continue
        call = stmt.value
        name = ast.unparse(call.func)
        if isinstance(stmt, ast.Assign) and len(stmt.targets)==1 and isinstance(stmt.targets[0], ast.Name):
            if name == 'argparse.ArgumentParser':
                parser = stmt.targets[0].id
                flags = {}
            elif parser and ast.unparse(call) == parser + '.parse_args()':
                namespace = stmt.targets[0].id
                break
        elif parser and name == parser + '.add_argument' and call.args:
            option = call.args[0]
            kw = {k.arg: k.value for k in call.keywords}
            if (isinstance(option, ast.Constant) and isinstance(option.value, str)
                    and re.fullmatch(r'--[A-Za-z][A-Za-z0-9_-]{0,63}', option.value)
                    and 'dest' not in kw and None not in kw and isinstance(kw.get('required'), ast.Constant)
                    and kw['required'].value is True):
                flags[option.value] = call
    if not namespace or len(writes(tree.body, namespace)) != 1 or len(writes(tree.body, parser)) != 1:
        return
    if any(isinstance(n, ast.arg) and n.arg == namespace for n in ast.walk(fn.args)):
        return
    uses, changed = {}, set()
    for stmt in fn.body:
        expr = stmt.test if isinstance(stmt, ast.If) else getattr(stmt, 'value', None)
        if isinstance(stmt, (ast.Assign, ast.Expr, ast.If, ast.Return)):
            for n in direct_reads(expr):
                if ast.unparse(n.value) == namespace and n.attr not in changed:
                    uses.setdefault(n.attr, n)
        if isinstance(stmt, (ast.Return, ast.Raise)):
            break
        changed.update(n.attr for n in ast.walk(stmt) if isinstance(n, ast.Attribute)
                       and not isinstance(n.ctx, ast.Load) and ast.unparse(n.value) == namespace)
    for flag, declaration in flags.items():
        attr = flag[2:].replace('-', '_')
        if attr in uses:
            inputs[flag] = (declaration, uses[attr])
    if all(k in inputs for k in ('--face','--audio')):
        return 'face_audio', [flags['--face'], flags['--audio'], uses['face'], uses['audio']]
    if flags:
        return 'other required inputs', list(flags.values())[:4]


def linear_proof(tree, fn, arg, use):
    """Follow the classifier object through known wrappers to its linear output."""
    if not isinstance(arg, ast.Name):
        return
    imports = writes(tree.body, 'nn')
    if (len(imports) != 1 or not isinstance(imports[0], ast.alias)
            or imports[0].name != 'torch.nn' or imports[0].asname != 'nn'):
        return
    before = [s for s in fn.body if s.lineno < use.lineno]
    assignments = [s for s in before if isinstance(s, ast.Assign) and len(s.targets)==1
                   and ast.unparse(s.targets[0]) == arg.id]
    if not assignments or len(assignments) != len(writes(before, arg.id)):
        return
    init, *wrappers = assignments
    if not isinstance(init.value, ast.Call):
        return
    for item in wrappers:
        call = item.value
        if not isinstance(call, ast.Call):
            return
        name = ast.unparse(call.func)
        if name == arg.id + '.cuda':
            continue
        if (name not in {'nn.parallel.DistributedDataParallel','nn.SyncBatchNorm.convert_sync_batchnorm'}
                or not call.args or ast.unparse(call.args[0]) != arg.id):
            return
    constructor = ast.unparse(init.value.func)
    if constructor == 'nn.Linear':
        return assignments
    defs = writes(tree.body, constructor)
    if len(defs)!=1 or not isinstance(defs[0],ast.ClassDef) or defs[0] not in tree.body:
        return
    methods = {n.name:n for n in defs[0].body if isinstance(n,ast.FunctionDef) and not n.decorator_list}
    if not {'__init__','forward'} <= methods.keys():
        return
    end = methods['forward'].body[-1]
    if not isinstance(end, ast.Return) or not isinstance(end.value, ast.Call):
        return
    layer = ast.unparse(end.value.func)
    if not layer.startswith('self.'):
        return
    members = [s for s in methods['__init__'].body if isinstance(s,ast.Assign)
               and len(s.targets)==1 and ast.unparse(s.targets[0])==layer]
    if (len(members)==1 and isinstance(members[0].value, ast.Call)
            and ast.unparse(members[0].value.func)=='nn.Linear'):
        return [*assignments, members[0], end]


def inspect_role(source, goal, inputs=None):
    tree = ast.parse(source)
    for fn, invoke in invoked(tree):
        calls = [s.value for s in statements(fn.body) if isinstance(s.value, ast.Call)]
        result = None
        if goal == 'training':
            result = training(tree, fn, calls)
        elif goal == 'inference':
            result = cli_inputs(tree, fn, inputs if inputs is not None else {})
        elif goal == 'evaluation':
            for call in calls:
                if not ast.unparse(call.func).split('.')[-1].startswith(('validate','evaluate')):
                    continue
                for arg in call.args:
                    proof = linear_proof(tree, fn, arg, call)
                    if proof:
                        result = 'linear_eval', [*proof, call]
                        break
                if not result:
                    result = 'other validation', [call]
                break
        if result:
            return result[0], [invoke, *result[1]]
    return 'unknown', []


def has_input_clue(text):
    """Suppress generic requests and ambiguous alternatives before model advice."""
    if re.search(r'不|非|别|无需|避免|跳过|或|还是|同时|禁止', text):
        return False
    rest = re.sub(r'推理|预测|推断|模型|运行|进行|一下|试试|尝试|可以|帮忙|这个|能否|[我想要请帮做跑只试用的下]', '', text)
    return len(re.findall(r'\w', rest)) >= 2


def compare(profile, stages, read, choose, goal, focus):
    if not 2 <= len(stages) <= 6 or len({s.entrypoint for s in stages}) != len(stages):
        return
    menu, roles, refs, inputs, hints = {}, {}, [], {}, {}
    for i, stage in enumerate(stages):
        path = stage.entrypoint
        if not path.endswith('.py'):
            return
        source = read(path)
        if not source:
            return
        reads = {}
        try:
            role, nodes = inspect_role(source, goal, reads)
        except (SyntaxError, ValueError, RecursionError):
            role, nodes = 'unknown', []
        ex = Extractor(profile, path, source)
        evidence = [ex.evidence(n.lineno) for n in nodes]
        refs.extend([stage.evidence, *evidence])
        key = f'select:{i}'
        roles[key] = role
        inputs[key] = sorted(reads)
        if reads:
            hints[stage.stage_id] = '；'.join(
                f'{flag} 声明 {path}:{decl.lineno}，读取 {path}:{use.lineno}'
                for flag, (decl, use) in list(reads.items())[:6])
            refs.extend(ex.evidence(n.lineno) for pair in list(reads.values())[:6] for n in pair)
        elif nodes and goal != 'inference':
            hints[stage.stage_id] = ', '.join(f'{path}:{n.lineno}' for n in nodes[1:])
        menu[key] = dict(path=path, role=role, lines=[e.text.strip()[:120] for e in evidence])
    wanted = {'training':'training','inference':'face_audio','evaluation':'linear_eval'}.get(goal)
    if goal != 'training' and focus != wanted:
        wanted = None
    matches = [k for k,v in roles.items() if v == wanted]
    other = {'training':'dataset preparation','inference':'other required inputs','evaluation':'other validation'}[goal]
    unique = len(matches)==1 and all(v in (wanted,other) for v in roles.values())
    allowed = [*menu, 'stop']
    semantic = isinstance(focus, dict)
    advice = (semantic and goal == 'inference' and has_input_clue(focus['text'])
              and all(0 < len(v) <= 6 for v in inputs.values())
              and len(set(map(tuple, inputs.values()))) == len(stages))
    if advice:
        context = dict(task='compare_inputs', text=focus['text'], inputs=inputs)
    else:
        context = dict(task='compare_entries', goal=goal, focus=None if semantic else focus,
                       files=menu, allowed=list(allowed))
    try:
        action = choose(context, list(allowed))
    except (OSError, HTTPException, TypeError, ValueError, KeyError, RecursionError):
        action = None
    if advice and isinstance(action, str) and action in menu:
        profile.suggested_stage_id = stages[int(action.split(':')[1])].stage_id
    accepted = not semantic and unique and action == matches[0]
    if accepted:
        profile.reviewed_stage_id = stages[int(action.split(':')[1])].stage_id
    labels = {'training':'包含反向传播和优化更新', 'dataset preparation':'构建数据集',
              'linear_eval':'线性分类评测', 'other validation':'其他评测',
              'face_audio':'人脸和音频输入', 'other required inputs':'其他必需输入', 'unknown':'证据不足'}
    if hints and not accepted:
        for key, stage in zip(menu, stages):
            hint = hints.get(stage.stage_id)
            if hint:
                profile.entry_hints[stage.stage_id] = hint if goal == 'inference' else labels[roles[key]] + ' · ' + hint
    detail = '，'.join(f"{v['path']}（{labels[v['role']]}）" for v in menu.values())
    profile.tool_events.append(event('比较候选入口', detail + ('。已核对目标与调用证据。' if accepted else '。保留候选供选择。'),
                                     *refs, status='observed' if accepted else 'unknown'))
