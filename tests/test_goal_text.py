import pytest
from test_repopilot_app import URL, PROBE, start, settled, client_for, profile_with
from test_checkpoint_paths import plan
from test_media_goal import DOC
from repopilot.environment_models import EnvironmentProfile
from repopilot.workflow_models import AnalysisRequest

TEXT = "我想用自己的图片测试这个模型，只有一台 Mac，不打算训练。"


def mac():
    return EnvironmentProfile(device_id="local",device_type="local",os="Darwin",cuda=False,mps=True)


@pytest.mark.parametrize("text,goal,kind", [(TEXT,"inference","image"),
    ("只用视频推理，不要训练","inference","video"), ("训练图片分类模型","training",None),
    ("用预训练权重评测模型","evaluation",None),("只做冒烟测试","smoke",None)])
def test_parse(text,goal,kind):
    request = AnalysisRequest(repository_url=URL, goal_text=text)
    assert (request.goal,request.input_kind)==(goal,kind)
    assert AnalysisRequest.model_validate_json(request.model_dump_json())==request


@pytest.mark.parametrize("options", [
    dict(goal_text=TEXT,goal="training"),dict(goal_text=TEXT,input_kind="video"),
    dict(goal_text="图片和视频都想推理"), dict(goal_text="先训练再推理"),
    dict(goal_text="随便试试"),dict(goal_text=TEXT,device_ids=["remote"]),
    dict(goal_text="不要图片，只用视频推理"),dict(goal_text="不做推理")])
def test_ambiguous(tmp_path, options):
    with client_for(tmp_path, lambda *_: profile_with(DOC)) as client:
        assert client.post("/api/tasks",json={"repository_url":URL,**options}).status_code==422


def test_scope(tmp_path):
    with client_for(tmp_path,lambda *_:profile_with(DOC),mac) as client:
        assert client.post("/api/devices/import",json=dict(device_id="gpu",output=PROBE)).status_code==201
        task=settled(client,start(client,goal_text=TEXT,inspect_local=True))
        assert [e["device_id"] for e in task["environments"]]==["local"]
        assert task["report"]["target_stages"]==["command:README.md:3"]
        assert task["report"]["devices"][0]["startup_validation"]=="not_run"
        if task["interrupts"]:
            prompt,=task["interrupts"]
            assert prompt["local_only"] and not prompt["probe_command"]
            assert client.post('/api/tasks/'+task['id']+'/resume',json=dict(interrupt_id=prompt["id"],
                action="supplement",device_ids=["gpu"])).status_code==422


def test_no_mac_snapshot(tmp_path):
    with client_for(tmp_path,lambda *_:profile_with(DOC)) as client:
        task=settled(client,start(client,goal_text=TEXT,inspect_local=True))
        assert not task["environments"]
        assert any("Mac" in n for n in task["notes"])


def test_training_is_not_erased(tmp_path):
    profile,_=plan()
    with client_for(tmp_path,lambda *_:profile,mac) as client:
        task=settled(client,start(client,goal_text="评测模型，不训练",inspect_local=True))
        device,=task['report']['devices']
        assert "command:README.md:1" in device["retained_stages"]
        assert any(c["field"]=="avoid_training" for s in device["stages"] for c in s["checks"])
        assert device["static_verdict"]!="可进入验证"


def test_training_waiver_is_per_device(tmp_path):
    from hashlib import sha256
    from fastapi.testclient import TestClient
    from repopilot.app import create_app

    profile,_ = plan()
    path = "checkpoints/best_model.pt"
    (tmp_path/"checkpoints").mkdir()
    (tmp_path/path).write_bytes(b"synthetic")
    inventory = dict(repository_url=profile.repository_url, commit=profile.commit, pins=[
        dict(consumer="command:README.md:2", input_path=path, sha256=sha256(b"synthetic").hexdigest(),
             compatibility_source="synthetic fixture for the selected evaluation")])
    app = create_app(tmp_path/"db",tmp_path/"profiles",artifact_root=tmp_path,
                     repository_reader=lambda *_: profile,local_probe=mac)
    with TestClient(app,base_url="http://localhost") as client:
        assert client.post("/api/devices/import",json=dict(device_id="gpu",output=PROBE)).status_code==201
        tid=start(client,goal_text="评测模型，不训练",inspect_local=True,artifact_inventory=inventory)
        report=settled(client,tid)["report"]
        devices={d["device_id"]:d for d in report["devices"]}
        for name,device in devices.items():
            assert ("command:README.md:1" in device["skipped_stages"]) == (name=="local")
            assert any(c["field"]=="avoid_training" for s in device["stages"]
                       for c in s["checks"]) == (name=="gpu")
        assert set(devices)=={"local","gpu"}
        decisions={e["device_id"]:e for e in report["decision_log"]
                   if e["stage_id"]=="command:README.md:1" and e["status"] in ("retained","skipped")}
        assert decisions["local"]["status"]=="skipped"
        assert decisions["gpu"]["status"]=="retained"
        assert all(path in e["detail"] and len(e["sources"])>=2 for e in decisions.values())
        assert "已核验" not in decisions["gpu"]["detail"]
