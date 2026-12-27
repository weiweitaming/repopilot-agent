import pytest
from pydantic import ValidationError

from repopilot.extract import Extractor, category
from repopilot.models import RepositoryProfile
from repopilot.stage_analyzer import analyze_stages, main, parse_command
from repopilot.stage_models import ReproductionDAG


def profile_for(**files):
    profile = RepositoryProfile(
        repository_url="https://github.com/example/pipeline", requested_ref="main", commit="1" * 40,
    )
    for path, text in files.items():
        Extractor(profile, path, text).scan(category(path))
    return profile


def test_documented_pipeline_uses_artifacts_instead_of_readme_order():
    profile = profile_for(**{
        "README.md": """# Reproduction
## Evaluation
python scripts/evaluate.py --input-file predictions.json
Evaluation uses a CPU.
## Training
python scripts/train.py --data-path data/processed.json --save-path runs/model.pt
Training used 8 A100 GPUs.
## Inference
python scripts/predict.py --checkpoint=runs/model.pt \\
  --output-file predictions.json
Inference uses a GPU with 8 GB VRAM.
## Data preparation
bash scripts/prepare.sh --output=data/processed.json
## System
Python 3.12
""",
        "scripts/train.py": 'if __name__ == "__main__":\n    main()\n',
    })
    dag = analyze_stages(profile)
    stages = {stage.kind: stage for stage in dag.stages}
    assert set(stages) == {"data_preparation", "training", "inference", "evaluation"}
    kinds = {stage.stage_id: stage.kind for stage in dag.stages}
    assert {(kinds[e.producer], kinds[e.consumer], e.artifact) for e in dag.dependencies} == {
        ("data_preparation", "training", "data/processed.json"),
        ("training", "inference", "runs/model.pt"),
        ("inference", "evaluation", "predictions.json"),
    }
    assert {item.value for item in stages["training"].resource_evidence} == {"Training used 8 A100 GPUs."}
    assert {item.value for item in stages["inference"].resource_evidence if item.kind == "hardware"} == {
        "Inference uses a GPU with 8 GB VRAM."
    }
    assert {item.value for item in stages["evaluation"].resource_evidence} == {"Evaluation uses a CPU."}
    assert [item.value for item in dag.unassigned_resource_evidence] == ["Python 3.12"]
    evidence = stages["inference"].evidence
    assert evidence.line_end == evidence.line_start + 1
    assert evidence.url.endswith(f"#L{evidence.line_start}-L{evidence.line_end}")
    assert "  --output-file predictions.json" in evidence.text
    assert all(edge.input_evidence.commit == profile.commit for edge in dag.dependencies)
    assert ReproductionDAG.model_validate_json(dag.model_dump_json()) == dag


def test_inference_with_external_checkpoint_has_no_training_edge():
    profile = profile_for(**{"README.md": """## Training
python train.py --save-path out/model.pt
## Inference
python -m pipeline.predict --weights assets/pretrained.pt
"""})
    dag = analyze_stages(profile)
    assert [stage.kind for stage in dag.stages] == ["training", "inference"]
    assert dag.stages[1].inputs[0].path == "assets/pretrained.pt"
    assert dag.dependencies == []


@pytest.mark.parametrize("text,warning", [
    ("python train.py --output results.pt\n"
     "python train.py --seed 2 --output results.pt\n"
     "python predict.py --checkpoint results.pt", "multiple outputs"),
    ("python train.py --input result.json --output model.pt\n"
     "python predict.py --checkpoint model.pt --output result.json", "Cycle detected"),
])
def test_ambiguous_dependencies_are_reported(text, warning):
    dag = analyze_stages(profile_for(**{"README.md": text}))
    assert dag.dependencies == []
    assert any(warning in note for note in dag.warnings)


def test_path_matches_do_not_cross_documents():
    dag = analyze_stages(profile_for(**{
        "experiment_a/README.md": "python train.py --output model.pt\n",
        "experiment_b/README.md": "python predict.py --checkpoint model.pt\n",
    }))
    assert len(dag.stages) == 2
    assert not dag.dependencies


def test_script_entrypoints_and_unsupported_shell_commands():
    dag = analyze_stages(profile_for(**{
        "README.md": "python train.py && python predict.py\npython train.py --output $OUT\n",
        "scripts/eval.py": 'if __name__ == "__main__":\n    evaluate()\n',
        "tests/test_cli.py": 'if __name__ == "__main__":\n    run_tests()\n',
    }))
    assert [(stage.kind, stage.discovery) for stage in dag.stages] == [("evaluation", "script_entrypoint")]
    assert dag.dependencies == []


def test_registered_console_usage_produces_a_smoke_stage():
    profile = profile_for(**{
        "README.md": "## Configure\nuv run setup-wizard\n## Run\nuv run news-radar [OPTIONS]\nuv run unrelated [OPTIONS]\n",
        "pyproject.toml": '[project.scripts]\nnews-radar = "app:main"\nsetup-wizard = "setup:main"\n',
    })
    stage, = analyze_stages(profile).stages
    assert (stage.kind, stage.entrypoint, stage.discovery) == ("smoke_test", "news-radar", "console_usage")
    assert stage.uses_python
    assert stage.evidence.line_start == 4
    assert stage.command == stage.evidence.text == "uv run news-radar [OPTIONS]"


def test_quoted_question_mark_preserves_inference_command():
    profile = profile_for(**{
        "README.md": '## Inference\npython sample.py --init_from=gpt2-xl --start="Why?"\n',
    })
    stage, = analyze_stages(profile).stages
    assert stage.kind == "inference"
    assert stage.evidence.line_start == 2
    assert parse_command(stage.command) == ("sample.py", ["--init_from=gpt2-xl", "--start=Why?"])


@pytest.mark.parametrize("tail", [
    '--start="Why?" && python train.py',
    '--start="Why?" > result.txt',
    '--start="Hello $NAME"',
    '--start="Hello $(date)"',
    '--start="Hello\x60date\x60"',
    "--start=Why?",
])
def test_simple_command_parser_still_rejects_active_shell_syntax(tail):
    assert parse_command(f"python sample.py {tail}") is None


def test_validator_rejects_dangling_dependency():
    dag = analyze_stages(profile_for(**{
        "README.md": "python train.py --save-path model.pt\npython predict.py --weights model.pt\n"
    }))
    payload = dag.model_dump()
    payload["dependencies"][0]["producer"] = "missing"
    with pytest.raises(ValidationError, match="unknown stage"):
        ReproductionDAG.model_validate(payload)


def test_original_profile_and_stage_cli(tmp_path, capsys, monkeypatch):
    report = tmp_path / "repo_report.json"
    profile = profile_for(**{"README.md": "python train.py --eval-only\n"})
    report.write_text(profile.model_dump_json(exclude_none=True), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["stage_analyzer", str(report)])
    main()
    dag = ReproductionDAG.model_validate_json(capsys.readouterr().out)
    assert dag.repository_url == profile.repository_url
    assert [stage.kind for stage in dag.stages] == ["evaluation"]
    assert not dag.dependencies


def test_rejects_mixed_commit_evidence():
    profile = profile_for(**{"README.md": "python train.py\n"})
    profile.commit = "2" * 40
    with pytest.raises(ValueError, match="Evidence commit differs"):
        analyze_stages(profile)
