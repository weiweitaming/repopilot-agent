import pytest
from fastapi.testclient import TestClient
from repopilot.app import create_app
from test_goal_text import TEXT, mac
from test_repopilot_app import URL, profile_with, settled
from test_media_goal import DOC

FREE = "帮我把这张街景里的车框出来，只有一台 Mac，不打算训练"


def client_for_model(tmp_path, choose):
    app = create_app(tmp_path/"db", tmp_path/"profiles",
                     repository_reader=lambda *args, **kwargs: profile_with(DOC), local_probe=mac, entry_chooser=choose)
    return TestClient(app, base_url="http://localhost")


def submit(client, text=FREE, **kw):
    return client.post("/api/tasks", json=dict(repository_url=URL, goal_text=text,
                       use_intent_model=True) | kw)


@pytest.mark.parametrize('text,action,line', [(FREE,'image',3),('帮我给这段录像中的行人画框','video',2)])
def test_model_once(tmp_path,text,action,line):
    calls=[]
    def choose(context, allowed):
        assert context == {"task":"interpret_goal", "text":text}
        calls.append(action)
        return action
    with client_for_model(tmp_path,choose) as client:
        response=submit(client,text)
        assert response.status_code==202, response.text
        task=settled(client,response.json()["id"])
        assert task["report"]["target_stages"]==[f"command:README.md:{line}"]
        summary=task["report"]["goal_summary"]
        assert "本机模型" in summary
        if text==FREE:
            assert "不训练" in summary and "仅本机 Mac" in summary
    assert calls==[action]


@pytest.mark.parametrize('action', ['video','training','evaluation','stop','run:0',None])
def test_reject_wrong_answer(tmp_path,action):
    with client_for_model(tmp_path,lambda *_:action) as client:
        assert submit(client).status_code==422
        assert not client.get('/api/tasks').json()


def test_rules_first(tmp_path):
    with client_for_model(tmp_path,lambda *_:pytest.fail()) as client:
        assert submit(client,TEXT).status_code==202
        for text in ['先训练再推理','不要图片，只用视频推理','给远程服务器上的车画框','不做推理']:
            assert submit(client,text).status_code==422
        assert submit(client,use_intent_model=False).status_code==422


def test_connection_failure(tmp_path):
    def choose(*_):
        raise TimeoutError('internal')
    with client_for_model(tmp_path,choose) as client:
        result=submit(client)
        assert result.status_code==422 and "internal" not in result.text
        assert '本机模型' in result.text


@pytest.mark.parametrize('text,expected',[("我只想看看能不能启动","smoke"),("帮我算一下准确率","evaluation")])
def test_constrained_actions(text,expected):
    from repopilot.intent import suggest_goal
    def choose(context, allowed):
        assert allowed==[expected,"stop"]
        return expected
    assert suggest_goal(text,choose)==expected
