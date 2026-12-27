import pytest
from test_device_routes import assess

CLI = """import argparse
def parser_factory():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cpu', type=str)
    p.add_argument('--fast', action='store_true', default=False)
    return p
def run(opts):
    if opts.fast:
        opts.device = 'gpu'
    model = load()
    if opts.device == 'gpu':
        model.cuda()
if __name__ == '__main__':
    opts = parser_factory().parse_args()
    run(opts)
"""

FLAG = """import torch
def generate(cfg, output):
    enabled = torch.cuda.is_available() and not cfg.cpu
    for model in models:
        if enabled and not cfg.parallel:
            model.cuda()
    for x in data:
        x = move_to_cuda(x) if enabled else x
def main(cfg):
    if cfg.file:
        with open(cfg.file) as f:
            return generate(cfg, f)
    else:
        return generate(cfg, stdout)
if __name__ == '__main__':
    main(config)
"""


@pytest.mark.parametrize('args,gpu', [('', False), ('--device cpu', False), ('--device gpu', True),
                                      ('--fast --device cpu', True)])
def test_cli_guard(args, gpu):
    result, checks = assess(CLI, args)
    if gpu:
        assert result.static_verdict.endswith('阻塞')
        assert any(c.field == 'cuda' and c.evidence.line_start == 12 for c in checks)
    else:
        assert any(c.selected_backend == 'cpu' and c.evidence.line_start == 11 for c in checks)
    assert result.startup_validation == 'not_run'


@pytest.mark.parametrize('cuda', [False, True, None])
def test_conditional_cuda(cuda):
    _, checks = assess(FLAG, cuda=cuda)
    route, = [c for c in checks if c.field == 'device_route']
    assert route.selected_backend == ('cpu' if cuda is False else None)
    assert route.status == ('met' if cuda is False else 'unknown')
    assert route.evidence.line_start == 3
    assert {6, 8} <= {e.line_start for e in route.trace}


@pytest.mark.parametrize('source', [
    CLI.replace('opts.fast:', 'unknown:'),
    CLI.replace('run(opts)\n', 'run(other)\n'),
    CLI.replace('model = load()', 'opts.device = unknown'),
    FLAG.replace('and not cfg.cpu', 'or cfg.cpu'),
    FLAG.replace('for model', 'enabled = override()\n    for model'),
    FLAG.replace('generate(cfg, stdout)', 'other(cfg, stdout)'),
    FLAG.replace('else x', 'else x.cuda()'),
])
def test_no_invented_cpu(source):
    _, checks = assess(source)
    assert not any(c.selected_backend == 'cpu' for c in checks)
