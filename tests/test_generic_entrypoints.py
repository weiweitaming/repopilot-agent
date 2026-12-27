"""Regressions from the first frozen ten-repository evaluation."""
from repopilot.artifact_resolver import resolve_artifacts
from repopilot.environment_models import EnvironmentProfile
from repopilot.feasibility_engine import evaluate_feasibility
from repopilot.stage_analyzer import analyze_stages, parse_command
from test_static_path import snapshot


def analyze(script, source, command=""):
    profile = snapshot({"train.py": b"", "predict.py": b"", "infer.py": b"",
                        "README.md": command.encode(), script: source.encode()})
    dag = analyze_stages(profile)
    device = EnvironmentProfile(device_id="mac", device_type="local", pytorch=True, cuda=False, mps=True)
    return evaluate_feasibility(profile, resolve_artifacts(profile, dag), [device])


COMMAND = "python generate.py --outdir=out --seeds=1 --network=https://example.invalid/model.pkl"
SOURCE = """import click
import torch
@click.command()
def generate_images():
    device = torch.device('cuda')
    with open_network() as f:
        model = load(f).to(device)
if __name__ == '__main__':
    generate_images()
"""


def test_click_generator_uses_cuda_inside_with():
    report = analyze("generate.py", SOURCE, COMMAND)
    stage, = report.remaining_dag.stages
    assert stage.kind == "inference" and stage.command == COMMAND
    check, = [c for c in report.devices[0].stages[0].checks if c.field == "cuda"]
    assert check.status == "unmet" and check.evidence.line_start == 5
    assert [e.line_start for e in check.trace] == [9, 7]


def test_no_inference_from_script_name_or_cuda_from_shadowed_name():
    assert not analyze("generate.py", SOURCE, "python generate.py --docs").target_stages
    report = analyze("generate.py", SOURCE.replace("as f:", "as device:"), COMMAND)
    assert not any(c.field == "cuda" for c in report.devices[0].stages[0].checks)


def test_generic_training_main():
    report = analyze("main.py", """def train():
    optimizer.step()
def main():
    for epoch in epochs:
        train()
if __name__ == '__main__':
    main()
""", "python main.py")
    stage, = report.remaining_dag.stages
    assert stage.kind == "training" and stage.command == "python main.py"


def test_trainer_script_without_command():
    report = analyze("projects/demo/example.py", """if __name__ == '__main__':
    engine = Trainer(cfg, model, train_dataset)
    engine.run()
""")
    stage, = report.remaining_dag.stages
    assert stage.kind == "training" and stage.discovery == "script_entrypoint"


def test_template_is_not_a_shell_command():
    template = "python run.py --model_type <model_type> --input_path input --output_path output"
    assert parse_command(template) is None
    report = analyze("run.py", """def process(model):
    return model.forward(sample)
def run():
    model = load_model()
    process(model)
if __name__ == '__main__':
    run()
""", template)
    stage, = report.remaining_dag.stages
    assert stage.kind == "inference" and stage.command is None


def test_unused_training_helper_is_not_an_entry():
    assert not analyze("main.py", """def train():
    optimizer.step()
if __name__ == '__main__':
    print("hello")
""", "python main.py").target_stages


def test_generic_candidates_do_not_displace_existing_imports(monkeypatch):
    monkeypatch.setattr("repopilot.repo_analyzer.MAX_FILES", 6)
    profile = snapshot({"README.md": b"python infer.py\n", "run.py": b"# unrelated\n"})
    assert "runner.py" in {s.path for s in profile.files_read}
    assert any(f.value == "cuda" for f in profile.startup["command:README.md:1"])
