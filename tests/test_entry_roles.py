import pytest
from test_entry_agent import scan, analyze_stages

SCRIPT = """import argparse
import torch
def options():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--eval', action='store_true')
    p.add_argument('--device', default='cuda')
    return p
def run(cfg):
    target = torch.device(cfg.device)
    net.to(target)
    if cfg.eval:
        evaluate(net)
        return
    for i in range(epochs):
        train_one_epoch(net, optimizer)
if __name__ == '__main__':
    parser = argparse.ArgumentParser(parents=[options()])
    opts = parser.parse_args()
    run(opts)
"""
CMD = 'python runner.py --eval --device cpu --weights eval.pth'


def review(code=SCRIPT, goal='training', command=CMD):
    def choose(ctx, allowed):
        return next((a for a in allowed if a.startswith(('select:', 'read:'))), 'stop')
    return scan(choose, {'README.md':'## Evaluation\n'+command, 'runner.py':code},
                goal=goal, single_process=True)


@pytest.mark.parametrize("code", [SCRIPT, SCRIPT.replace("train_one_epoch(net, optimizer)", "optimizer.step()"),
                                    SCRIPT.replace("action='store_true'", "type=bool, default=False")])
def test_review_preserves_both_roles(code):
    p = review(code, command=CMD.replace("--eval ", "--eval true ") if "type=bool" in code else CMD)
    stages = analyze_stages(p).stages
    candidate, = [s for s in stages if s.kind=='training']
    documented, = [s for s in stages if s.kind=='evaluation']
    assert candidate.command is None and candidate.inputs == []
    assert documented.command.startswith("python runner.py --eval") and documented.inputs[0].path=='eval.pth'
    assert not any(f.kind=='backend' for f in p.startup[documented.stage_id])
    fact, = [f for f in p.startup[candidate.stage_id] if f.kind=='backend']
    assert fact.value=='cuda' and fact.evidence.line_start==6
    assert any(e.line_start==10 for e in fact.trace)
    assert any(e.action=='复核入口角色' for e in p.tool_events)


@pytest.mark.parametrize("code", [
    SCRIPT.replace("action='store_true'", 'default=True'),
    SCRIPT.replace('    return p', '    p.set_defaults(eval=True)\n    return p'),
    SCRIPT.replace('    run(opts)', '    opts.eval = True\n    run(opts)'),
    SCRIPT.replace('    if cfg.eval:', '    cfg.eval = True\n    if cfg.eval:'),
    SCRIPT.replace('train_one_epoch(net, optimizer)', 'evaluate(net)'),
    SCRIPT.replace('    for i', '    return\n    for i'),
    SCRIPT.replace('parser.parse_args()', "parser.parse_args(['--eval'])"),
])
def test_no_unverified_training_path(code):
    assert not any(s.kind=='training' for s in analyze_stages(review(code)).stages)


def test_evaluation_still_uses_documented_command():
    stage, = analyze_stages(review(goal='evaluation')).stages
    assert stage.kind=='evaluation' and stage.command==CMD


@pytest.mark.parametrize("cmd", [
    'python runner.py --eval=false',
    'python runner.py --eval false',
    'python runner.py -- --eval',
    'python runner.py --eval --eval',
])
def test_no_ambiguous_mode_override(cmd):
    assert not any(s.kind == 'training' for s in analyze_stages(review(command=cmd)).stages)


def test_direct_parser_and_renamed_gate():
    code = SCRIPT.replace("parser = argparse.ArgumentParser(parents=[options()])", "parser = options()")
    code = code.replace("--eval", "--validate-only").replace("cfg.eval", "cfg.validate_only")
    p = review(code, command=CMD.replace('--eval', '--validate-only'))
    assert any(s.kind == 'training' and not s.command for s in analyze_stages(p).stages)


def test_zero_iterations_do_not_establish_training():
    assert not any(s.kind == 'training' for s in analyze_stages(review(SCRIPT.replace('range(epochs)', 'range(0)'))).stages)
