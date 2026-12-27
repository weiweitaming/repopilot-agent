import json

from test_entry_agent import scan
from test_evidence_planner import run, plan
from test_repopilot_app import client_for, start, settled, PROBE, COMMIT


def test_planned_checks_report_only_observed_results():
    profile = run(plan)
    events = profile.tool_events
    assert [e.action for e in events if e.action not in {"模型选择补查","检查源码"}] == [
        "检查动态导入", "追踪设备选择", "追踪权重路径"]
    assert sum(e.action=="模型选择补查" for e in events)==3
    assert events[-1].detail.endswith("weights/demo.pt")
    assert [s.line_start for s in events[-1].sources]==[4,5]
    assert all(COMMIT in s.url for event in events for s in event.sources)
    assert "torch.load(" not in json.dumps([e.model_dump() for e in events])


def test_rejected_action_not_logged_as_result():
    profile=scan(lambda *_:"select:UNTRUSTED")
    event,=profile.tool_events
    assert event.status=="unknown"
    assert "UNTRUSTED" not in event.model_dump_json()
    assert not event.sources


def test_resume_replaces_device_summary_not_tool_history(tmp_path):
    actions=iter(["read:0","select:0"])
    profile=scan(lambda *_:next(actions))
    with client_for(tmp_path,lambda *_:profile) as client:
        tid=start(client)
        first=settled(client,tid)
        prompt,=first["interrupts"]
        assert first["report"]["decision_log"][-1]["action"]=="设备待确认"
    with client_for(tmp_path,lambda *_:None) as client:
        assert client.post(f"/api/tasks/{tid}/resume",json=dict(interrupt_id=prompt["id"],action="supplement",
            probes=[dict(device_id="lab",output=PROBE)])).status_code==202
        task=settled(client,tid)
        events=client.get(f"/api/tasks/{tid}/report").json()["decision_log"]
        assert task["tool_events"]==first["tool_events"]
        assert sum(e["action"]=="模型建议入口" for e in events)==1
        assert not any(e["action"]=="设备待确认" for e in events)
        assert any(e["device_id"]=="lab" and e["status"]=="retained" for e in events)
