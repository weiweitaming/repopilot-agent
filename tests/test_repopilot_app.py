from hashlib import sha256
import json
import sqlite3
from threading import Barrier
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient

from repopilot.app import create_app
from repopilot.environment_models import EnvironmentProfile
from repopilot.extract import Extractor
from repopilot.models import RepositoryProfile


URL = "https://github.com/example/project"
COMMIT = "4" * 40
PROBE = """REPOPILOT_ENV_BEGIN_V1
os	Linux
architecture	x86_64
memory_total_kib	16777216
REPOPILOT_ENV_END_V1
"""


def profile_with(readme):
    profile = RepositoryProfile(repository_url=URL, commit=COMMIT, requested_ref="HEAD")
    Extractor(profile, "README.md", readme).scan("readme")
    return profile


def client_for(root, reader, probe=None):
    def local():
        return EnvironmentProfile(device_id="local", device_type="local", memory_total_bytes=16 * 1024**3)

    app = create_app(root / "tasks.db", root / "profiles", repository_reader=reader, local_probe=probe or local)
    return TestClient(app, base_url="http://localhost")


def start(client, **options):
    payload = {"repository_url": URL, "inspect_local": False} | options
    response = client.post("/api/tasks", json=payload)
    assert response.status_code == 202, response.text
    return response.json()["id"]


def settled(client, stage_id):
    deadline = monotonic() + 5
    while monotonic() < deadline:
        response = client.get(f"/api/tasks/{stage_id}")
        assert response.status_code == 200, response.text
        result = response.json()
        if result["status"] not in {"queued", "running"}:
            return result
        sleep(.03)
    pytest.fail("Workflow never settled")


def test_fanout_starts_repository_and_environment_together(tmp_path):
    parallel = Barrier(2, timeout=3)
    profile = profile_with("## Inference\npython infer.py\n")

    def read(*args):
        parallel.wait()
        return profile

    def inspect():
        parallel.wait()
        return EnvironmentProfile(device_id="local", device_type="local")

    with client_for(tmp_path, read, inspect) as client:
        result = settled(client, start(client, inspect_local=True))
        assert result["status"] == "completed", result["error"]
        assert len(result["environments"]) == 1
        assert result["report"]["remaining_dag"]["stages"][0]["kind"] == "inference"


def test_resume_after_restart_uses_persisted_repository_analysis(tmp_path):
    profile = profile_with("## Inference\nMinimum RAM: 8 GiB\npython infer.py\n")
    calls = []

    def read(url, ref):
        calls.append((url, ref))
        return profile

    with client_for(tmp_path, read) as client:
        task_id = start(client)
        first = settled(client, task_id)
        assert first["status"] == "waiting_input"
        prompt, = first["interrupts"]
        assert prompt["kind"] == "missing_information"
        assert "REPOPILOT_ENV_BEGIN_V1" in prompt["probe_command"]

    with client_for(tmp_path, read) as client:
        payload = {
            "interrupt_id": prompt["id"], "action": "supplement",
            "probes": [{"device_id": "lab", "device_type": "web_terminal", "output": PROBE}],
        }
        assert client.post(f"/api/tasks/{task_id}/resume", json=payload).status_code == 202
        assert client.post(f"/api/tasks/{task_id}/resume", json=payload).status_code == 409
        completed = settled(client, task_id)
        assert completed["status"] == "completed", completed["error"]
        assert completed["interrupts"] == []
        assert completed["environments"][0]["device_id"] == "lab"
        checks = completed["report"]["devices"][0]["stages"][0]["checks"]
        assert any(check["field"] == "memory_total_bytes" and check["status"] == "met" for check in checks)
        assert completed["decision"]["execution"] == "analysis_only"
        assert client.get(f"/api/tasks/{task_id}/report").json() == completed["report"]
        assert client.get("/api/tasks").json()[0]["id"] == task_id
        assert calls == [(URL, None)]


def test_goal_choices_validate_before_resume(tmp_path):
    profile = profile_with("## Inference\npython infer.py --device cpu\npython infer.py --device cuda\n")
    with client_for(tmp_path, lambda *args: profile) as client:
        task_id = start(client, inspect_local=True)
        waiting = settled(client, task_id)
        prompt, = waiting["interrupts"]
        assert prompt["kind"] == "target_stage"
        assert len(prompt["options"]) == 2
        endpoint = f"/api/tasks/{task_id}/resume"
        assert client.post(endpoint, json={
            "interrupt_id": prompt["id"], "action": "select_stage", "stage_id": "bad",
        }).status_code == 422
        selected = prompt["options"][1]["stage_id"]
        assert client.post(endpoint, json={
            "interrupt_id": prompt["id"], "action": "select_stage", "stage_id": selected,
        }).status_code == 202
        completed = settled(client, task_id)
        assert completed["status"] == "completed", completed["error"]
        assert completed["report"]["target_stages"] == [selected]
        assert len(completed["report"]["remaining_dag"]["stages"]) == 1


def test_smoke_goal_uses_documented_smoke_entrypoint(tmp_path):
    profile = profile_with("## Running tests\npytest\n")
    with client_for(tmp_path, lambda *args: profile) as client:
        completed = settled(client, start(client, goal="smoke", inspect_local=True))
        assert completed["status"] == "completed", completed["error"]
        assert completed["report"]["remaining_dag"]["stages"][0]["kind"] == "smoke_test"


def test_device_import_and_listing(tmp_path):
    with client_for(tmp_path, lambda *args: profile_with("")) as client:
        assert client.get("/api/devices").json() == []
        imported = client.post("/api/devices/import", json={"device_id": "node-1", "device_type": "ssh", "output": PROBE})
        assert imported.status_code == 201, imported.text
        assert client.post("/api/devices/import", json={"device_id": "local", "output": PROBE}).status_code == 422
        assert client.post("/api/devices/local").status_code == 200
        assert [item["device_id"] for item in client.get("/api/devices").json()] == ["local", "node-1"]
        assert "REPOPILOT_ENV_BEGIN_V1" in client.get("/api/probe").text


def test_interface_and_separate_analysis_dag(tmp_path):
    with client_for(tmp_path, lambda *args: profile_with("")) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert "复现可行性分析" in page.text
        assert client.get("/assets/app.js").status_code == 200
        graph = client.get("/api/analysis-dag").json()
        assert {item["id"] for item in graph["nodes"]} >= {"repository", "environment", "supplement"}
        assert any(edge["source"] == "master" and edge["target"] == "repository" for edge in graph["edges"])
        assert "/api/tasks/{task_id}/resume" in client.get("/openapi.json").json()["paths"]


def test_repository_errors_and_invalid_input(tmp_path):
    def error(*args):
        raise ValueError("Git fetch timed out")

    with client_for(tmp_path, error) as client:
        invalid = client.post("/api/tasks", json={"repository_url": "https://token@example.test/project"})
        assert invalid.status_code == 422
        assert "token@" not in invalid.text
        assert client.post("/api/tasks", headers={"Origin": "https://example.test"},
                           json={"repository_url": URL}).status_code == 403
        failed = settled(client, start(client))
        assert failed["status"] == "failed"
        assert failed["error"] == "Git fetch timed out"


def test_supplying_verified_weights_only_rechecks_affected_nodes(tmp_path, monkeypatch):
    from repopilot import master_agent

    profile = profile_with(
        "## Training\nMinimum GPUs: 8\npython train.py --output model.pt\n"
        "## Inference\nMinimum RAM: 4 GiB\npython infer.py --checkpoint model.pt\n"
    )
    weights = b"pinned integration fixture"
    (tmp_path / "model.pt").write_bytes(weights)
    calls = []
    actual_stages = master_agent.analyze_stages

    def stages(data):
        calls.append("stages")
        return actual_stages(data)

    monkeypatch.setattr(master_agent, "analyze_stages", stages)
    app = create_app(tmp_path / "tasks.db", tmp_path / "profiles", artifact_root=tmp_path,
                     repository_reader=lambda *args: profile,
                     local_probe=lambda: EnvironmentProfile(
                         device_id="local", device_type="local", memory_total_bytes=16 * 1024**3,
                     ))
    with TestClient(app, base_url="http://localhost") as client:
        task_id = start(client, inspect_local=True)
        first = settled(client, task_id)
        assert first["status"] == "waiting_input"
        stage_id, = first["report"]["target_stages"]
        inventory = {
            "repository_url": URL, "commit": COMMIT, "pins": [
                {"consumer": stage_id, "input_path": "model.pt", "sha256": sha256(weights).hexdigest(),
                 "compatibility_source": "Known fixture artifact"},
            ],
        }
        assert client.post(f"/api/tasks/{task_id}/resume", json={
            "interrupt_id": first["interrupts"][0]["id"], "action": "supplement", "artifact_inventory": inventory,
        }).status_code == 202
        result = settled(client, task_id)
        assert result["status"] == "completed", result["error"]
        assert result["report"]["artifact_device"] == "local"
        assert len(result["report"]["skipped_stages"]) == 1
        assert [item["kind"] for item in result["report"]["remaining_dag"]["stages"]] == ["inference"]
        assert calls == ["stages"]


def test_server_recovers_a_queued_resume(tmp_path):
    profile = profile_with("## Inference\npython infer.py\n")
    with client_for(tmp_path, lambda *args: profile) as client:
        task_id = start(client)
        prompt, = settled(client, task_id)["interrupts"]
    with sqlite3.connect(tmp_path / "tasks.db") as db:
        db.execute("UPDATE repopilot_tasks SET status = 'queued', resume = ? WHERE id = ?", (
            json.dumps({"id": prompt["id"], "answer": {"action": "finish"}}), task_id,
        ))
    with client_for(tmp_path, lambda *args: pytest.fail("Repository analysis ran again")) as client:
        completed = settled(client, task_id)
        assert completed["status"] == "completed", completed["error"]
        assert completed["decision"]["outcome"] == "unknown"


def test_remaining_blockers_can_request_another_supplement(tmp_path):
    profile = profile_with("## Inference\nMinimum RAM: 8 GiB\npython infer.py\n")
    with client_for(tmp_path, lambda *args: profile) as client:
        task_id = start(client)
        first, = settled(client, task_id)["interrupts"]
        incomplete = PROBE.replace("memory_total_kib\t16777216\n", "")
        endpoint = f"/api/tasks/{task_id}/resume"
        assert client.post(endpoint, json={
            "interrupt_id": first["id"], "action": "supplement",
            "probes": [{"device_id": "lab", "output": incomplete}],
        }).status_code == 202
        second, = settled(client, task_id)["interrupts"]
        assert second["id"] != first["id"]
        assert client.post(endpoint, json={"interrupt_id": first["id"], "action": "finish"}).status_code == 409
        assert client.post(endpoint, json={"interrupt_id": second["id"], "action": "finish"}).status_code == 202
        assert settled(client, task_id)["status"] == "completed"
