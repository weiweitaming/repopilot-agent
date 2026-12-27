"""Checkpointed orchestration for the RepoPilot analysis pipeline."""
from collections.abc import Callable
from operator import add
from pathlib import Path
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from .decision_log import explain
from .artifact_models import ArtifactInventory, ArtifactResolution
from .artifact_resolver import required_stages, resolve_artifacts
from .environment_inspector import inspect_local, load_environments, probe_command
from .environment_models import EnvironmentProfile
from .feasibility_engine import evaluate_feasibility
from .feasibility_models import FeasibilityCheck, FeasibilityReport, RequirementsManifest
from .intent import training_subtasks
from .models import RepositoryProfile
from .repo_analyzer import analyze_repository
from .stage_analyzer import analyze_stages, distributed_launcher, parse_command
from .stage_models import ReproductionDAG
from .workflow_models import AnalysisRequest, WorkflowReply


class AnalysisState(TypedDict, total=False):
    request: dict
    workers: Annotated[list[dict], add]
    repository: dict
    environments: list[dict]
    reproduction_dag: dict
    target_stages: list[str]
    artifact_inventory: dict | None
    requirements: dict | None
    resolution: dict
    evaluation: dict
    missing_information: list[dict]
    artifacts_changed: bool
    finish: bool
    decision: dict
    error: str
    notes: list[str]


GOAL_STAGE = {"smoke": "smoke_test", "inference": "inference", "evaluation": "evaluation", "training": "training"}


def models(values, model):
    return [model.model_validate(value) for value in values]


def prepare(state: AnalysisState):
    request = AnalysisRequest.model_validate(state["request"])
    return {
        "artifact_inventory": request.artifact_inventory.model_dump(mode="json") if request.artifact_inventory else None,
        "requirements": request.requirements.model_dump(mode="json") if request.requirements else None,
        "notes": [],
    }


def fan_out(state: AnalysisState):
    worker_input = {"request": state["request"]}
    return [Send("repository", worker_input), Send("environment", worker_input)]


def collect(state: AnalysisState):
    workers = {result["node"]: result for result in state["workers"]}
    source = workers["repository"]
    environment = workers["environment"]
    if source.get("error"):
        return {"error": source["error"]}
    return {
        "repository": source["profile"],
        "environments": environment["profiles"],
        "reproduction_dag": analyze_stages(RepositoryProfile.model_validate(source["profile"])).model_dump(mode="json"),
        "notes": environment["notes"],
    }


MEDIA_LABELS = {"image": "图片", "video": "视频"}


def command_media(command):
    """Recognize one literal source file without accessing the user's filesystem."""
    parsed = parse_command(command or "")
    if not parsed:
        return None
    args = parsed[1]
    values = []
    for index, token in enumerate(args):
        if token == "--":
            break
        key, sep, value = token.partition("=")
        if key not in {"--source", "--input", "--input-file"}:
            continue
        if not sep:
            if index + 1 >= len(args) or args[index + 1].startswith("-"):
                return None
            value = args[index + 1]
        following = index + (1 if sep else 2)
        if following < len(args) and not args[following].startswith("-"):
            return None
        values.append(value)
    if len(values) != 1 or any(c in values[0] for c in "*?[]#") or "://" in values[0]:
        return None
    name = values[0].lower()
    if name.endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")):
        return "image"
    if name.endswith((".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")):
        return "video"
    return None


def select_goal(state: AnalysisState):
    request = AnalysisRequest.model_validate(state["request"])
    dag = ReproductionDAG.model_validate(state["reproduction_dag"])
    candidates = [stage for stage in dag.stages if stage.kind == GOAL_STAGE[request.goal]]
    if request.single_process:
        candidates = [s for s in candidates if not distributed_launcher(s.command)]
    media = {s.stage_id: command_media(s.command) for s in candidates} if request.goal == "inference" else {}
    if request.input_kind:
        candidates = [s for s in candidates if media[s.stage_id] == request.input_kind]
        label = MEDIA_LABELS[request.input_kind]
        if not candidates and not request.target_stage_id:
            return {"target_stages": [], "notes": state["notes"] +
                    [f"已识别的命令中没有明确的{label}文件示例，无法自动匹配。"]}
        if len(candidates) == 1 and not request.target_stage_id:
            chosen = candidates[0]
            evidence = chosen.evidence
            return {"target_stages": [chosen.stage_id], "notes": state["notes"] +
                    [f"根据 {evidence.path} 第 {evidence.line_start} 行的输入文件后缀选中{label}示例。尚未核验输入文件。"]}
    if request.target_stage_id:
        if any(stage.stage_id == request.target_stage_id for stage in candidates):
            return {"target_stages": [request.target_stage_id]}
        return {"error": "Selected target stage does not match the repository and goal"}
    from .training_focus import has_training_clue
    subtasks = training_subtasks(request.goal_text) if request.goal == 'training' else set()
    profile = state.get("repository", {})
    review = profile.get("training_review")
    if (len(subtasks) == 1 and review and profile.get("training_match") == "path"
            and profile.get("training_shortlist") == [review["stage_id"]]
            and any(s.stage_id == review["stage_id"] for s in candidates)):
        return {"target_stages": [review["stage_id"]], "notes": state["notes"] + [review["detail"]]}
    confirm_training = bool(subtasks) or (request.single_process and request.goal == "training"
                        and has_training_clue(request.goal_text)
                        and any(s.discovery == "model_candidate" for s in candidates))
    if request.single_process and not confirm_training:
        selected = state.get("repository", {}).get("reviewed_stage_id")
        if selected and not request.input_kind and any(s.stage_id == selected for s in candidates):
            return {"target_stages": [selected], "notes": state["notes"] +
                    ["根据源码核对候选入口，其他命令仍保留。"]}
        reviewed = [s for s in candidates if s.discovery == "model_candidate"]
        if reviewed:
            return {"target_stages": [s.stage_id for s in reviewed],
                    "notes": state["notes"] + ["模型建议检查该入口，仅评估静态证据，启动方式和参数尚未验证。"]}
        if not candidates:
            return {"target_stages": [], "notes": state["notes"] + ["未找到符合单进程目标的入口。"]}
    if len(candidates) == 1 and not confirm_training:
        return {"target_stages": [candidates[0].stage_id]}
    if not candidates:
        return {"target_stages": [], "notes": state["notes"] + ["No documented stage matches the requested goal"]}
    question = "有多个候选入口，请选择要评估的复现阶段。"
    if request.input_kind:
        question = f"有多个{label}输入示例，请选择要评估的命令。"
    elif set(media.values()) == {"image", "video"}:
        question = "你要处理图片还是视频？请选择对应的推理命令。"
    profile = state.get("repository", {})
    hints = profile.get("entry_hints", {})
    if hints and not request.input_kind and set(media.values()) != {"image", "video"}:
        question = ("请核对各入口的必需参数，选择与你的输入相符的命令。"
                    if request.goal == "inference" else "根据源码中的操作，你要评估哪个入口？")
    if not hints and len({s.section.text for s in candidates if s.section}) > 1:
        hints = {s.stage_id: f"{s.evidence.path}:{s.evidence.line_start} · {s.section.text.lstrip('# ').strip()[:100]}"
                 for s in candidates if s.section}
    extra = {}
    if request.goal == "training":
        titles = profile.get("training_titles", {})
        hints = dict(hints)
        for s in candidates:
            if s.stage_id in titles and s.stage_id not in profile.get("entry_hints", {}):
                hints[s.stage_id] = f"{s.evidence.path}:{s.evidence.line_start} · {titles[s.stage_id]}"
        subset = [s for s in candidates if s.stage_id in profile.get("training_shortlist", [])]
        if 0 < len(subset) < len(candidates):
            extra = {"shortlist": [s.stage_id for s in subset], "match": profile["training_match"]}
            path = subset[0].entrypoint
            question = (f"你要用 {path} 的哪一组配置训练？" if len(subset)>1
                        else f"你要评估 {path} 这条训练路径吗？")
        elif len(candidates)>1 and titles:
            question = "请选择训练任务和对应的配置。可按脚本路径或文档标题筛选。"
    if subtasks and not extra:
        question = f"请核对候选入口是否适合{'、'.join(sorted(subtasks))}。可选择入口或结束选择。"
    elif confirm_training and not extra:
        question = "已找到候选脚本，尚未核实具体训练任务和参数。请选择要评估的入口，或结束选择。"
    selection = WorkflowReply.model_validate(interrupt({
        **extra,
        "kind": "target_stage",
        "question": question,
        "options": [
            {"stage_id": stage.stage_id, "entrypoint": stage.entrypoint,
             **({"hint": hints[stage.stage_id]} if stage.stage_id in hints else {}),
             **({"suggested": True} if stage.stage_id == profile.get("suggested_stage_id") else {}),
             "input_kind": media.get(stage.stage_id), "command": stage.command, "evidence": stage.evidence.model_dump(mode="json")}
            for stage in candidates
        ],
    }))
    if selection.action == "finish":
        return {"target_stages": [], "notes": state["notes"] + ["No target stage was selected"]}
    if selection.action != "select_stage" or not any(stage.stage_id == selection.stage_id for stage in candidates):
        return {"error": "Invalid target stage selection"}
    return {"target_stages": [selection.stage_id]}


def find_missing(report: FeasibilityReport):
    missing = []
    if report.remaining_dag.stages and not report.devices:
        missing.append({"field": "device_profile", "blocking": True, "detail": "缺少目标设备的环境清单。"})
    supported = any(device.outcome == "supported" for device in report.devices)
    for device in report.devices:
        if device.outcome == "hardware_insufficient":
            continue
        for stage in device.stages:
            for check in stage.checks:
                if check.status != "unknown":
                    continue
                missing.append({
                    "device_id": device.device_id, "stage_id": stage.stage_id, "field": check.field,
                    "category": check.category,
                    "blocking": not supported and check.category in {"hardware", "software", "artifact"},
                    "detail": check.detail, "verification_hint": check.verification_hint,
                })
    return missing


def decide(state: AnalysisState):
    if state.get("error"):
        return {}
    report = FeasibilityReport.model_validate(state["evaluation"])
    outcomes = {device.outcome for device in report.devices}
    order = ("supported", "software_missing", "unknown", "hardware_insufficient")
    return {
        "decision": {"outcome": next((outcome for outcome in order if outcome in outcomes), "unknown"),
                     "execution": "analysis_only"},
    }


def build_analysis_graph(
    checkpointer,
    profiles_dir: Path,
    *,
    artifact_root: Path | None = None,
    repository_reader: Callable = analyze_repository,
    entry_chooser: Callable | None = None,
    local_probe: Callable = inspect_local,
):
    def repository(state: AnalysisState):
        request = AnalysisRequest.model_validate(state["request"])
        try:
            options = {}
            if entry_chooser is not None and not request.target_stage_id:
                options = {"goal": GOAL_STAGE[request.goal], "chooser": entry_chooser}
                if request.single_process:
                    options["single_process"] = True
                    from .entry_compare import entry_focus
                    focus = entry_focus(request.goal_text, request.goal)
                    if (not focus and request.allow_input_advice and request.goal in {'inference', 'training'}
                            and request.goal_text):
                        focus = {'text': request.goal_text}
                    if focus and not request.input_kind:
                        options["focus"] = focus
            subtasks = training_subtasks(request.goal_text) if request.goal == "training" else set()
            if subtasks:
                options["goal"] = "training"
                options.setdefault("focus", {})["subtasks"] = sorted(subtasks)
            profile = repository_reader(request.repository_url, request.ref, **options)
            if request.goal == "training" and request.goal_text and not request.target_stage_id:
                from .training_focus import focus_training
                profile = profile.model_copy(deep=True)
                focus_training(profile, request, entry_chooser)
        except (ValueError, OSError) as error:
            return {"workers": [{"node": "repository", "error": str(error)}]}
        return {"workers": [{"node": "repository", "profile": profile.model_dump(mode="json")}]}

    def environment(state: AnalysisState):
        request = AnalysisRequest.model_validate(state["request"])
        notes = []
        profiles = {}
        if profiles_dir.is_dir():
            try:
                profiles = {profile.device_id: profile for profile in load_environments(profiles_dir)}
            except (ValueError, OSError):
                notes.append("Saved environment profiles could not be read")
        if request.inspect_local:
            try:
                profiles["local"] = local_probe()
            except (ValueError, OSError):
                notes.append("The local environment probe could not be refreshed")
        if request.device_ids is not None:
            for device_id in sorted(set(request.device_ids) - profiles.keys()):
                notes.append(f"Environment profile unavailable: {device_id}")
            profiles = {
                device_id: profile for device_id, profile in profiles.items()
                if device_id in request.device_ids or (device_id == "local" and request.inspect_local)
            }
        intent = request.intent
        if intent:
            notes.append(intent.summary())
            if intent.mac_only:
                profiles = {k: d for k, d in profiles.items() if k == "local" and d.device_type == "local"
                            and (d.os or "").lower() in {"darwin", "macos", "mac os x"}}
                if not profiles:
                    notes.append("缺少已确认的本机 Mac 快照，请在 Mac 上刷新本机检测。")
        return {"workers": [{"node": "environment", "notes": notes,
                             "profiles": [profile.model_dump(mode="json") for profile in profiles.values()]}]}

    def artifacts(state: AnalysisState):
        profile = RepositoryProfile.model_validate(state["repository"])
        dag = ReproductionDAG.model_validate(state["reproduction_dag"])
        inventory = ArtifactInventory.model_validate(state["artifact_inventory"]) if state.get("artifact_inventory") else None
        resolution = resolve_artifacts(profile, dag, state["target_stages"], inventory=inventory,
                                       artifact_root=artifact_root if inventory else None)
        return {"resolution": resolution.model_dump(mode="json")}

    def feasibility(state: AnalysisState):
        profile = RepositoryProfile.model_validate(state["repository"])
        resolution = ArtifactResolution.model_validate(state["resolution"])
        devices = models(state["environments"], EnvironmentProfile)
        manifest = RequirementsManifest.model_validate(state["requirements"]) if state.get("requirements") else None
        if manifest:
            original = ReproductionDAG.model_validate(state["reproduction_dag"])
            valid_stages = {stage.stage_id for stage in original.stages}
            if any(item.stage_id not in valid_stages for item in manifest.stages):
                raise ValueError("Requirements manifest refers to an unknown reproduction stage")
            retained = {stage.stage_id for stage in resolution.remaining_dag.stages}
            if len(devices) != 1 or devices[0].device_id != "local" or devices[0].device_type != "local":
                retained = required_stages(resolution.target_stages, original.dependencies)
            manifest = manifest.model_copy(update={"stages": [s for s in manifest.stages if s.stage_id in retained]})
        artifact_device = "local" if state.get("artifact_inventory") and any(
            device.device_id == "local" and device.device_type == "local" for device in devices
        ) else None
        evaluation = evaluate_feasibility(profile, resolution, devices, artifact_device=artifact_device,
                                          requirements_manifest=manifest)
        intent = AnalysisRequest.model_validate(state["request"]).intent
        if intent:
            evaluation.goal_summary = intent.summary()
        if intent and intent.avoid_training:
            training = {s.stage_id: s for s in evaluation.remaining_dag.stages if s.kind == "training"}
            for device in evaluation.devices:
                for stage in device.stages:
                    if stage.stage_id not in training:
                        continue
                    stage.checks.append(FeasibilityCheck(
                        category="artifact", field="avoid_training", status="unknown",
                        evidence=training[stage.stage_id].evidence,
                        detail="当前路径仍依赖训练，与不训练的目标冲突。",
                        verification_hint="请核验该设备上可替代训练的权重和其他必需产物。"))
                    if stage.outcome == "supported":
                        stage.outcome = "unknown"
                    if device.outcome == "supported":
                        device.outcome = "unknown"
        request = AnalysisRequest.model_validate(state["request"])
        label = {"training":"训练", "evaluation":"评测", "smoke":"冒烟测试", "inference":"推理"}[request.goal]
        if request.input_kind:
            label += " · " + MEDIA_LABELS[request.input_kind]
        evaluation.decision_log = explain(profile, ReproductionDAG.model_validate(state["reproduction_dag"]),
                                          resolution, evaluation, label)
        return {"evaluation": evaluation.model_dump(mode="json"), "missing_information": find_missing(evaluation)}

    def supplement(state: AnalysisState):
        pending = [item for item in state["missing_information"] if item["blocking"]]
        intent = AnalysisRequest.model_validate(state["request"]).intent
        local_only = bool(intent and intent.mac_only)
        reply = WorkflowReply.model_validate(interrupt({
            "local_only": local_only,
            "kind": "missing_information",
            "question": ("仅评估本机 Mac。可补充复核清单，或保留未知项生成报告。" if local_only
                         else "请补充目标设备或产物信息。也可以保留未知项并生成报告。"),
            "items": pending,
            "probe_command": probe_command() if not local_only and any(
                item.get("category") in {"hardware", "software"} or item["field"] == "device_profile"
                for item in pending
            ) else None,
            "accepts_artifact_pins": artifact_root is not None,
        }))
        if reply.action == "finish":
            return {"artifacts_changed": False, "finish": True}
        if reply.action != "supplement":
            return {"error": "Invalid response to the missing information request"}
        if local_only and reply.devices:
            return {"error": "仅本机 Mac 模式不能添加其他设备。"}
        devices = {value["device_id"]: value for value in state["environments"]}
        devices.update({item.device_id: item.model_dump(mode="json") for item in reply.devices})
        updates = {"environments": list(devices.values()),
                   "artifacts_changed": reply.artifact_inventory is not None, "finish": False}
        if reply.artifact_inventory:
            updates["artifact_inventory"] = reply.artifact_inventory.model_dump(mode="json")
        if reply.requirements:
            updates["requirements"] = reply.requirements.model_dump(mode="json")
        return updates

    def after_feasibility(state: AnalysisState):
        if any(item["blocking"] for item in state["missing_information"]):
            return "supplement"
        return "decision"

    def after_supplement(state: AnalysisState):
        if state.get("error") or state.get("finish"):
            return "decision"
        return "artifacts" if state["artifacts_changed"] else "feasibility"

    graph = StateGraph(AnalysisState)
    for name, node in {
        "master": prepare, "repository": repository, "environment": environment, "stages": collect,
        "target": select_goal, "artifacts": artifacts, "feasibility": feasibility,
        "supplement": supplement, "decision": decide,
    }.items():
        graph.add_node(name, node)
    graph.add_edge(START, "master")
    graph.add_conditional_edges("master", fan_out, ["repository", "environment"])
    graph.add_edge(["repository", "environment"], "stages")
    graph.add_conditional_edges("stages", lambda state: "decision" if state.get("error") else "target",
                                ["decision", "target"])
    graph.add_conditional_edges("target", lambda state: "decision" if state.get("error") else "artifacts",
                                ["decision", "artifacts"])
    graph.add_edge("artifacts", "feasibility")
    graph.add_conditional_edges("feasibility", after_feasibility, ["supplement", "decision"])
    graph.add_conditional_edges("supplement", after_supplement, ["decision", "artifacts", "feasibility"])
    graph.add_edge("decision", END)
    return graph.compile(checkpointer=checkpointer)
