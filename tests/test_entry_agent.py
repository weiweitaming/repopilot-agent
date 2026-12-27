from fastapi.testclient import TestClient
import pytest

from repopilot.app import create_app
from repopilot.environment_models import EnvironmentProfile
from repopilot.models import RepositoryProfile, SourceFile
from repopilot.repo_analyzer import scan_snapshot
from repopilot.stage_analyzer import analyze_stages
from test_repopilot_app import URL, COMMIT, start, settled

SOURCE = """import torch
if __name__ == "__main__":
    torch.zeros(1).cuda()
"""


def scan(chooser=None, files=None, goal="inference", **options):
    data = files or {"demo.py": SOURCE}
    profile = RepositoryProfile(repository_url=URL, requested_ref=COMMIT, commit=COMMIT)
    sources = [SourceFile(path=p, size=len(v), blob="0"*40) for p, v in data.items()]
    return scan_snapshot(profile, sources, lambda s: data[s.path], goal=goal, chooser=chooser, **options)


def test_entry_model_api_path(tmp_path):
    actions = iter(["read:0", "select:0"])
    def choose(context, allowed):
        assert context["goal"] == "inference"
        return next(actions)
    def reader(url, ref, **options):
        return scan(**options)
    app = create_app(tmp_path/"db", tmp_path/"profiles", repository_reader=reader, entry_chooser=choose,
                     local_probe=lambda: EnvironmentProfile(device_type="local", device_id="local",
                                                            pytorch=True, cuda=False, mps=True))
    with TestClient(app, base_url="http://localhost") as client:
        state = settled(client, start(client, inspect_local=True, ref=COMMIT))
        assert state["status"] == "completed"
        report = state["report"]
        stage, = report["remaining_dag"]["stages"]
        assert stage["discovery"] == "model_candidate"
        assert stage["command"] is None and stage["evidence"]["line_start"] == 2
        checks = report["devices"][0]["stages"][0]["checks"]
        assert any(c["field"] == "cuda" and c["status"] == "unmet" and c["evidence"]["line_start"] == 3
                   for c in checks)


@pytest.mark.parametrize("action", ["select:0", "read:../secret", "run:0", "stop", None])
def test_reject_invalid_or_unread_selection(action):
    assert not analyze_stages(scan(lambda *_: action)).stages


def test_timeout_and_disabled():
    def timeout(*args):
        raise TimeoutError
    assert scan(timeout).warnings
    assert not analyze_stages(scan()).stages
    assert analyze_stages(scan(lambda *_: pytest.fail(), {"infer.py": SOURCE})).stages


def test_bounded_retry_and_verified_anchor():
    actions = iter(["read:0", "read:1", "select:1"])
    def choose(context, allowed):
        assert "select:0" not in allowed
        return next(actions)
    profile = scan(choose, {"a.py": '# if __name__ == "__main__":\n', "b.py": SOURCE})
    assert analyze_stages(profile).stages[0].entrypoint == "b.py"


def test_compares_previews_then_inspects_selected_script():
    def choose(context, allowed):
        assert "torch" in context["previews"]["1"]
        assert "train" in context["previews"]["0"]
        return "select:1" if "select:1" in allowed else "read:1"
    profile = scan(choose, {"fit.py": "def train(): pass", "run.py": SOURCE})
    assert analyze_stages(profile).stages[0].entrypoint == "run.py"


@pytest.mark.parametrize("goal,command,script", [
    ("inference", "python segment/predict.py --weights other.pt", "detect.py"),
    ("training", "torchrun --nproc_per_node=8 train.py --epochs 40", "train.py"),
])
def test_single_process_rechecks_incompatible_entries(tmp_path, goal, command, script):
    actions = iter(["read:0", "select:0"])
    def choose(context, allowed):
        assert context["single_process"] and context["files"]["0"] == script
        assert context["rejected"][0]["command"] == command
        return next(actions)
    def reader(url, ref, **options):
        return scan(files={"README.md": command, script: SOURCE}, **options)
    app = create_app(tmp_path/"db", tmp_path/"profiles", repository_reader=reader, entry_chooser=choose,
                     local_probe=lambda: EnvironmentProfile(device_type="local", device_id="local",
                                                            pytorch=True, cuda=False, mps=True))
    with TestClient(app, base_url="http://localhost") as client:
        state = settled(client, start(client, inspect_local=True, goal=goal, single_process=True))
        assert state["status"] == "completed"
        assert len(state["reproduction_dag"]["stages"]) == 2
        report = state["report"]
        stage, = report["remaining_dag"]["stages"]
        assert stage["entrypoint"] == script and stage["discovery"] == "model_candidate"
        assert stage["command"] is None and stage["inputs"] == []
        assert report["devices"][0]["stages"][0]["checks"][0]["field"] == "torch"
        assert state["notes"]


def test_single_process_never_silently_selects_distributed_command():
    from repopilot.master_agent import select_goal
    profile = scan(files={"README.md": "torchrun --nproc_per_node=8 train.py"})
    dag = analyze_stages(profile)
    req = dict(repository_url=URL, goal="training", single_process=True)
    state = dict(request=req, reproduction_dag=dag.model_dump(), notes=[])
    assert select_goal(state)["target_stages"] == []
    req["target_stage_id"] = dag.stages[0].stage_id
    assert "error" in select_goal(state)
    req["single_process"] = False
    assert select_goal(state)["target_stages"] == [dag.stages[0].stage_id]

COG = """from cog import BasePredictor
import torch
class Service(BasePredictor):
    def setup(self):
        self.net = load(
        ).to('cuda')
    @torch.inference_mode()
    def predict(self, image):
        return self.net(image)
    def train(self):
        model.train().to('mps')
"""


def review(files, goal="inference"):
    def choose(ctx, allowed):
        if "read:0" in allowed:
            return "read:0"
        return "select:0" if "select:0" in allowed else "stop"
    return scan(choose, files, goal, single_process=True)


def test_host_setup_is_traced_only_for_verified_predictor():
    p = review({"serve.py": COG})
    facts = p.startup["candidate:serve.py"]
    assert [(f.value, f.evidence.line_start) for f in facts if f.kind == "backend"] == [("cuda", 6)]
    assert any(f.kind == "unresolved" and "host" in f.value for f in facts)


@pytest.mark.parametrize("code", [COG.replace("from cog", "from local"),
                                    COG.replace("def predict", "def train_only"),
                                    COG.replace("def setup", "def prepare")])
def test_not_a_verified_predictor(code):
    assert "candidate:serve.py" not in review({"serve.py": code}).startup


def test_common_evaluation_does_not_pick_architecture():
    files = {"README.md": "python eval_linear.py --evaluate --arch a\npython eval_linear.py --evaluate --arch b",
             "eval_linear.py": SOURCE}
    files["README.md"] += "\n## Evaluation\n./data/get_davis.sh"
    p = review(files, "evaluation")
    facts = p.startup["candidate:eval_linear.py"]
    assert any(f.kind == "backend" and f.value == "cuda" for f in facts)
    assert any(f.kind == "unresolved" and "variant" in f.value for f in facts)
    assert all(s.command is None for s in analyze_stages(p).stages if s.discovery == "model_candidate")
    files["README.md"] += "\npython eval_other.py --evaluate"
    files["eval_other.py"] = SOURCE
    assert not any(k.startswith("candidate:") for k in review(files, "evaluation").startup)
