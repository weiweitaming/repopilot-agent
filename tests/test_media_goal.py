import pytest
from test_repopilot_app import client_for, profile_with, settled, start, URL

DOC = """## Inference
python detect.py --weights net.pt --source clip.mp4
python detect.py --weights net.pt --source=images/cat.JPG
"""


@pytest.mark.parametrize("kind,line", [("image", 3), ("video", 2)])
def test_unique(tmp_path, kind, line):
    with client_for(tmp_path, lambda *_: profile_with(DOC)) as client:
        task = settled(client, start(client, input_kind=kind, single_process=True))
        assert task["report"]["target_stages"] == [f"command:README.md:{line}"]
        stage, = task["report"]["remaining_dag"]["stages"]
        assert stage["evidence"]["line_start"] == line
        assert stage["inputs"][0]["path"] == "net.pt"


def test_ask_and_resume(tmp_path):
    with client_for(tmp_path, lambda *_: profile_with(DOC)) as client:
        tid = start(client)
        prompt, = settled(client, tid)["interrupts"]
        assert "图片" in prompt["question"] and "视频" in prompt["question"]
        assert [o["input_kind"] for o in prompt["options"]] == ["video", "image"]
        response = client.post(f"/api/tasks/{tid}/resume",json=dict(interrupt_id=prompt["id"],
            action="select_stage", stage_id=prompt["options"][1]["stage_id"]))
        assert response.status_code == 202
        assert settled(client, tid)["report"]["target_stages"] == ["command:README.md:3"]


def test_ask_between_images(tmp_path):
    with client_for(tmp_path, lambda *_: profile_with(DOC+"python detect.py --source b.png\n")) as client:
        prompt, = settled(client, start(client, input_kind="image"))["interrupts"]
        assert [o["input_kind"] for o in prompt["options"]] == ["image","image"]


@pytest.mark.parametrize("source", ["clip.mp4", "camera", "0", "a.jpg --source b.mp4", "data.jpg/", "a.jpg b.mp4"])
def test_no_false_match(tmp_path, source):
    with client_for(tmp_path, lambda *_: profile_with("## Inference\npython infer.py --source "+source+"\n")) as client:
        task = settled(client, start(client, input_kind="image"))
        assert not task["report"]["target_stages"]


def test_non_inference_rejected(tmp_path):
    with client_for(tmp_path, lambda *_: profile_with(DOC)) as client:
        assert client.post("/api/tasks",json=dict(repository_url=URL,goal="training",input_kind="image")).status_code==422
