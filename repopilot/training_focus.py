"""Suggest a training script, never a configuration or a final decision."""
from http.client import HTTPException
from pathlib import PurePosixPath
import re

from .intent import training_subtasks
from .stage_analyzer import distributed_launcher, find_stages, script_subtasks


def titles_for(stages, contents):
    """Use only cached Markdown headings above a documented example."""
    by_doc = {}
    for s in stages:
        doc = s.evidence.path
        if s.kind == 'training' and PurePosixPath(doc).name.lower().startswith('readme'):
            by_doc.setdefault(doc, {})[s.evidence.line_start] = s.stage_id
    for doc, lines in by_doc.items():
        headings = {}
        fence = None
        for i, line in enumerate(contents.get(doc, '').splitlines(), 1):
            if i in lines and headings:
                yield lines[i], ' / '.join(headings.values())[:160]
            line = line.strip()
            if line.startswith(('~~~', '```')):
                if fence is None or fence == line[0]:
                    fence = None if fence else line[0]
            match = re.match(r'^(#{1,6})\s+(.+)', line)
            if match and fence is None:
                level = len(match[1])
                headings = {k:v for k,v in headings.items() if k < level}
                headings[level] = match[2][:80]


def has_training_clue(text):
    if not text:
        return False
    clue = re.sub(r'训练|微调|模型|运行|进行|一下|试试|尝试|可以|帮忙|这个|一个|能否|[我想要请帮做跑只试用的下]', '', text)
    return len(re.findall(r'\w', clue)) >= 2


def focus_training(profile, request, choose):
    if (request.goal != 'training' or not request.goal_text or request.target_stage_id
            or (profile.reviewed_stage_id and not training_subtasks(request.goal_text))):
        return
    text = request.goal_text
    if re.search(r'不|非|(?<![识类区判])别|无需|避免|跳过|或|还是|同时|禁止|以及|\b(?:or|not|and)\b', text, re.I):
        return
    stages = [s for s in find_stages(profile)[0] if s.kind=='training'
              and not (request.single_process and distributed_launcher(s.command))]
    groups = {}
    for s in stages:
        groups.setdefault(s.entrypoint, []).append(s)
    if len(groups) < 2:
        return
    wanted = training_subtasks(text)
    if len(wanted) > 1:
        return
    if wanted:
        roles = {path: script_subtasks(PurePosixPath(path).stem) for path in groups}
        matches = [path for path, kinds in roles.items() if kinds == wanted]
        if len(matches) == 1:
            profile.training_shortlist = [s.stage_id for s in groups[matches[0]]]
            profile.training_match = 'path'
            return
        if not matches and all(roles.values()):
            return
    if all(s.discovery=='model_candidate' for s in stages):
        return

    # Whole path components only. Substrings like GAN in DCGAN are ambiguous.
    tokens = set(re.findall(r'[a-z0-9][a-z0-9_.-]*', text.lower()))
    tokens -= {'py','sh','train','training','run','scripts','main','model','models','fit','src'}
    matches = []
    for path in groups:
        p = PurePosixPath(path.lower())
        if tokens.intersection({*p.parts, p.stem}):
            matches.append(path)
    if len(matches)==1:
        path, = matches
        reason = 'path'
    else:
        if (matches or not request.allow_input_advice or choose is None or len(groups)>32
                or not has_training_clue(text)):
            return
        menu = {}
        for i,(path,items) in enumerate(groups.items()):
            title = next((profile.training_titles[s.stage_id] for s in items
                          if s.stage_id in profile.training_titles), '')
            menu[f'select:{i}'] = {'path':path,'heading':title}
        try:
            answer = choose({'task':'training_focus','text':text,'candidates':menu},[*menu,'stop'])
        except (OSError,HTTPException,ValueError,TypeError,KeyError,RecursionError):
            return
        if not isinstance(answer,str) or answer not in menu:
            return
        path = menu[answer]['path']
        reason = 'model'
    if wanted and roles[path] and roles[path] != wanted:
        return
    profile.training_shortlist = [s.stage_id for s in groups[path]]
    profile.training_match = reason


def retain_templates(profile, sources, read, text):
    """Preserve a documented script for confirmation without inheriting launcher arguments."""
    from .decision_log import event
    from .extract import Extractor
    from .models import Finding
    from .stage_analyzer import parse_command, stage_types, uses_launcher
    from .training_evidence import template_branch, training_mode

    if not has_training_clue(text):
        return
    retained = {s.entrypoint for s in find_stages(profile)[0]
                if s.kind == 'training' and not distributed_launcher(s.command)}
    checked = set()
    for item in list(profile.findings):
        if item.kind != 'command' or item.scope != 'readme':
            continue
        command = item.value
        incomplete = command.endswith(chr(92))
        parsed = parse_command(command[:-1] if incomplete else command)
        if not parsed or not (incomplete or uses_launcher(command)):
            continue
        target, args = parsed
        if not target.endswith('.py') or not training_mode(args):
            continue
        if any(a.partition('=')[0] in {'--eval', '--eval-only', '--eval_only', '--evaluate', '--test', '--help'}
               for a in args) or any(a == 'TRAIN.ENABLE' and args[i+1:i+2] in (['False'], ['false'], ['0'])
                                    for i, a in enumerate(args)):
            continue
        heading = stage_types(item.section.text) if item.section else set()
        if heading != {'training'} and not any(a.partition('=')[0] in {
                '--train_data', '--train-data', '--do_train'} for a in args):
            continue
        doc = item.evidence
        matches = {target, (PurePosixPath(doc.path).parent / target).as_posix()}.intersection(sources)
        if len(matches) != 1:
            continue
        path, = matches
        if path in retained or path in checked or len(checked) >= 8:
            continue
        checked.add(path)
        content = read(path)
        lines = template_branch(content) if content else None
        if not lines:
            continue
        ex = Extractor(profile, path, content)
        refs = [ex.evidence(n) for n in lines]
        profile.findings.append(Finding(kind='entrypoint', value='training',
            scope='single_process_candidate', basis='mention', evidence=refs[0]))
        profile.tool_events.append(event('核对训练模板', path + ' · 单进程、配置与训练分支待确认', doc, *refs))
