"""Observable tool results and device-specific plan explanations, without prompts."""
from typing import Literal

from pydantic import BaseModel, Field


class SourceLink(BaseModel):
    path: str
    line_start: int
    url: str


class DecisionEvent(BaseModel):
    action: str
    detail: str
    status: Literal["observed", "unknown", "retained", "skipped", "blocked"] = "observed"
    device_id: str | None = None
    stage_id: str | None = None
    sources: list[SourceLink] = Field(default_factory=list)


def event(action, detail, *sources, **options):
    links = {s.url: SourceLink.model_validate(s, from_attributes=True) for s in sources if s}
    return DecisionEvent(action=action, detail=detail, sources=list(links.values()), **options)


def explain(profile, dag, resolution, evaluation, goal):
    """Summarize the current assessment after any user supplements."""
    stages = {s.stage_id: s for s in dag.stages}
    events = [event("复现目标", evaluation.goal_summary or goal),
              event("静态扫描", f"已读取 {len(profile.files_read)} 个文件，识别 {len(stages)} 个阶段。")]
    events.extend(profile.tool_events)
    if profile.training_review and evaluation.target_stages == [profile.training_review.stage_id]:
        events.append(profile.training_review)
    for key in evaluation.target_stages:
        stage = stages[key]
        events.append(event("选定入口", stage.command or stage.entrypoint, stage.evidence, stage_id=key))
        for fact in profile.startup.get(key, []):
            if fact.kind == "unresolved" and fact.value in {"dynamic device", "checkpoint source", "dynamic startup"}:
                title = {"dynamic device": "设备选择", "checkpoint source": "权重来源",
                         "dynamic startup": "动态调用"}[fact.value]
                events.append(event(title, "静态证据不足。", fact.evidence, stage_id=key, status="unknown"))
    if not evaluation.target_stages:
        events.append(event("入口待确认", "未选定目标，未对具体路径作出判断。", status="unknown"))
    elif not evaluation.devices:
        events.append(event("设备待确认", "没有匹配的设备快照。", status="unknown"))
    for device in evaluation.devices:
        retained = set(device.retained_stages)
        verified = {(e.consumer, e.artifact) for e in resolution.satisfied_dependencies}
        owner = device.device_id == evaluation.artifact_device
        checked = {(c.consumer, c.input_path) for c in resolution.checks if c.status == "verified"} if owner else set()
        for key in [*device.retained_stages, *device.skipped_stages]:
            stage = stages[key]
            skip = key not in retained
            reason = "本次选定的目标。" if key in evaluation.target_stages else ""
            refs = [stage.evidence]
            if not reason:
                edges = [e for e in dag.dependencies if e.producer == key and e.consumer in retained
                         and ((e.consumer, e.artifact) in verified if skip else (e.consumer, e.artifact) not in checked)]
                for edge in edges:
                    refs.extend([edge.save_evidence or edge.output_evidence, edge.input_evidence])
                paths = "、".join(dict.fromkeys(e.artifact for e in edges))
                if skip:
                    reason = (f"本设备已核验可复用输入 {paths}，无需重新生成。" if paths and owner
                              else "依赖该阶段的下游任务已跳过。")
                else:
                    reason = (f"下游仍需 {paths}，本设备尚无可复用凭据。" if paths else "目标路径仍依赖该阶段。")
            events.append(event(stage.entrypoint, reason, *refs, stage_id=key, device_id=device.device_id,
                                status="skipped" if skip else "retained"))
        for stage in device.stages:
            for check in stage.checks:
                if check.category == "artifact" and check.field != "avoid_training" and check.status == "unknown":
                    events.append(event("核对输入", check.field + " · 缺少可复用证据。", check.evidence, *check.trace,
                                        stage_id=stage.stage_id, device_id=device.device_id, status="unknown"))
                    continue
                if check.field != "avoid_training" and check.status != "unmet" and not check.route_mode:
                    continue
                events.append(event("设备路径" if check.route_mode else "约束检查", check.detail,
                                    check.evidence, *check.trace, stage_id=stage.stage_id, device_id=device.device_id,
                                    status={"met":"observed", "unknown":"unknown", "unmet":"blocked"}[check.status]))
    return events
