import pytest
from test_evidence_planner import run, plan, ID

SCRIPT = """import argparse
import torch
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='weights/demo.pth')
    args = parser.parse_args()
    model.load_state_dict(torch.load(args.model_path)['params'])
if __name__ == '__main__':
    main()
"""


@pytest.mark.parametrize('source,expected', [
    (SCRIPT, True),
    (SCRIPT.replace('weights/demo', '../demo'), False),
    (SCRIPT.replace('    model.', '    args.model_path = other\n    model.'), False),
    (SCRIPT.replace('type=str', 'type=custom'), False),
    (SCRIPT.replace("default=", "dest='other', default="), False),
    (SCRIPT.replace('parse_args()', "parse_args(['--model_path', 'other.pt'])"), False),
])
def test_cli_path(source, expected):
    facts = run(plan, source).startup[ID]
    items = [f for f in facts if f.kind == 'input']
    assert bool(items) == expected
    if expected:
        assert items[0].value == 'weights/demo.pth'
        assert [e.line_start for e in items[0].trace] == [6,7]
    else:
        assert any(f.value=='checkpoint source' for f in facts)
