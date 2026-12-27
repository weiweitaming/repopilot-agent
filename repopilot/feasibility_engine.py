"""Match retained reproduction stages against existing device snapshots."""
import argparse
from pathlib import Path

from packaging.version import InvalidVersion, Version
from packaging.specifiers import SpecifierSet
from pydantic import ValidationError

from .artifact_models import ArtifactCheck, ArtifactResolution
from .artifact_resolver import resolve_artifacts
from .environment_inspector import load_environments
from .device_routes import route_check
from .environment_models import EnvironmentProfile, GPUProfile
from .feasibility_models import (
    DeviceEvaluation, FeasibilityCheck, FeasibilityReport, Outcome, Requirement,
    RequirementsManifest, StageEvaluation,
)
from .models import Evidence, RepositoryProfile, StartupFact
from .resource_requirements import repository_python, stage_requirements
from .stage_analyzer import analyze_stages
from .static_outcome import classify


HARDWARE_FIELDS = {
    "physical_cores": "physical_core_count",
    "logical_cpus": "logical_cpu_count",
    "ram_bytes": "memory_total_bytes",
    "disk_available_bytes": "disk_available_bytes",
}
GPU_METRICS = {"gpu_count", "vram_per_gpu_bytes", "gpu_vendor"}


def compare_hardware(requirement: Requirement, device: EnvironmentProfile) -> FeasibilityCheck:
    field = HARDWARE_FIELDS[requirement.metric]
    actual = getattr(device, field)
    if actual is None:
        status = "unknown"
        detail = f"Device snapshot does not report {field}"
    elif actual < requirement.minimum:
        status = "unmet"
        detail = f"Reported {field} is below the required minimum"
    else:
        status = "met"
        detail = f"Reported {field} meets the required minimum"
    return FeasibilityCheck(category="hardware", field=field, status=status,
                            detail=detail, observed=actual, requirements=[requirement],
                            verification_hint="Refresh the probe in the target working environment" if status == "unknown" else None)


def gpu_vendor(gpu: GPUProfile) -> str | None:
    name = gpu.name.lower()
    if gpu.source == "nvidia-smi" or name.startswith("nvidia "):
        return "nvidia"
    if name.startswith(("amd ", "advanced micro devices ", "ati ")):
        return "amd"
    if name.startswith("apple "):
        return "apple"
    if name.startswith("intel "):
        return "intel"
    return None


def compare_gpus(requirements: list[Requirement], device: EnvironmentProfile) -> FeasibilityCheck:
    count = max((item.minimum for item in requirements if item.metric == "gpu_count"), default=1)
    minimum_vram = max((item.minimum for item in requirements if item.metric == "vram_per_gpu_bytes"), default=0)
    vendors = {item.vendor for item in requirements if item.metric == "gpu_vendor"}
    definite = 0
    possible = 0
    available = 0
    for gpu in device.gpus:
        vendor = gpu_vendor(gpu)
        if vendors and vendor is not None and vendors != {vendor}:
            continue
        memory = gpu.memory_total_bytes if gpu.memory_type != "unified" else None
        if minimum_vram and memory is not None and memory < minimum_vram:
            continue
        possible += 1
        if (not vendors or vendor is not None) and (not minimum_vram or memory is not None):
            definite += 1
            if gpu.memory_free_bytes is None or gpu.memory_free_bytes >= minimum_vram:
                available += 1
    if device.gpu_status != "detected":
        status = "unknown"
        observed = None
        detail = "Visible GPUs are unknown"
    elif definite >= count and available < count:
        status = "unknown"
        observed = definite
        detail = "GPU capacity meets the requirement, but free VRAM was below the threshold at observation"
    elif definite >= count:
        status = "met"
        observed = definite
        detail = f"{definite} visible GPUs meet all stated GPU requirements"
    elif possible >= count:
        status = "unknown"
        observed = definite
        detail = f"Only {definite} of {count} required GPUs can be confirmed from reported vendor and VRAM"
    else:
        status = "unmet"
        observed = definite
        detail = f"Only {possible} visible GPUs can meet all stated GPU requirements; {count} needed"
    return FeasibilityCheck(category="hardware", field="qualifying_gpus", status=status,
                            detail=detail, observed=observed, requirements=requirements,
                            verification_hint="Check visible devices and free VRAM in the target runtime" if status == "unknown" else None)


def compare_software(requirement: Requirement, device: EnvironmentProfile) -> FeasibilityCheck:
    tool = device.software.get(requirement.software)
    version = tool.version if tool is not None else None
    if tool and tool.status == "not_found":
        status = "unmet"
        detail = "Required software was not found on the probed PATH"
    elif not tool or tool.status != "detected" or version is None:
        status = "unknown"
        detail = "Required software version is unknown"
    else:
        try:
            compatible = SpecifierSet(requirement.specifier).contains(Version(version))
        except InvalidVersion:
            status = "unknown"
            detail = "Reported software version cannot be compared"
        else:
            status = "met" if compatible else "unmet"
            detail = "Installed version meets the constraint" if compatible else "Installed version differs from the constraint"
    return FeasibilityCheck(category="software", field=requirement.software, status=status,
                            detail=detail, observed=version, requirements=[requirement],
                            verification_hint="Check the version in the environment intended for this stage" if status == "unknown" else None)


def repository_checks(profile: RepositoryProfile, device: EnvironmentProfile) -> list[FeasibilityCheck]:
    checks = []
    for finding in repository_python(profile):
        try:
            requirement = Requirement(metric="software_version", software="python", specifier=finding.value,
                                      evidence=finding.evidence, basis="declared_requirement")
        except ValidationError:
            checks.append(FeasibilityCheck(category="software", field="python", status="unknown",
                                           detail="Repository Python constraint could not be parsed",
                                           evidence=finding.evidence))
        else:
            checks.append(compare_software(requirement, device))
    return checks


def artifact_check(consumer: str, path: str, evidence: Evidence, result: ArtifactCheck | None, output=None) -> FeasibilityCheck:
    fields = dict(category="artifact", field=path, evidence=evidence)
    if result is None:
        return FeasibilityCheck(
            **fields, status="unknown", detail="Input availability on this device is unknown",
            verification_hint="Verify this stage input on the selected device with Artifact Resolver",
        )
    status = "unknown"
    if result.evidence.commit != evidence.commit:
        return FeasibilityCheck(**fields, status="unknown", detail="Artifact evidence comes from another commit")
    fields["artifact_evidence"] = result
    if path == "Output" and output is not None and output.consumer == consumer:
        if result.status == "verified" and output.reusable:
            status = "met"
    elif (result.status == "verified" and result.pin is not None
            and (result.pin.consumer, result.pin.input_path) == (consumer, path)
            and result.observed_sha256 == result.pin.sha256.lower()):
        status = "met"
    elif result.status in {"missing", "digest_mismatch"}:
        status = "unmet"
    return FeasibilityCheck(**fields, status=status, detail=result.detail, observed=result.status)


def outcome(checks: list[FeasibilityCheck]) -> Outcome:
    return classify((c.category, c.status, c.required) for c in checks)


def startup_check(fact: StartupFact, device: EnvironmentProfile) -> FeasibilityCheck:
    if fact.kind == "cli_backend" and fact.value == "cpu":
        return FeasibilityCheck(category="software", field="device_route", status="met", required=True,
            evidence=fact.evidence, trace=fact.trace, route_mode="default", selected_backend="cpu",
            device_evidence="--device 默认值为 cpu", detail="该调用默认把数据或模型转移至 CPU。",
            known_issue="仅核对指定调用，其他阶段、算子和内存尚未验证。")
    if fact.kind in {"guarded_route", "automatic_route", "explicit_route"}:
        return route_check(fact, device)
    field = fact.value
    if fact.kind in {"unresolved", "alternative"}:
        alternative = fact.kind == "alternative"
        details = {"conditional CUDA callback": "评测回调包含 CUDA 调用，尚未确认分派条件与实际调用。",
                   "spawn worker count": "已定位多进程工作函数，实际进程数和单进程启动方式仍需验证。",
                   "distributed initialization": "入口初始化分布式进程组，单进程启动条件待确认。",
                   "library export": "仅检查公开库函数默认路径，包级导出、权重与实际调用尚未验证。",
                   "inference variant": "仅核对推理命令共有的启动条件，具体权重与参数待选。",
                   "training directory": "相邻目录示例和训练循环指向此脚本，实际工作目录及启动参数待确认。",
                   "training template": "训练开关与参数更新已有源码依据，示例中的变量尚未解析，启动参数待确认。",
                   "training variant": "仅核对训练共有的启动条件，数据、超参数及恢复方式仍待选择。",
                   "checkpoint resolver": "已定位传给权重解析函数的默认路径，文件可用性和加载结果尚未验证。",
                   "evaluation variant": "只核对多条命令共有的启动条件，具体模型与参数待选。",
                   "Cog host setup → predict": "检查 Cog 宿主调用的 setup 初始化方法，宿主配置和预测执行尚未验证。"}
        return FeasibilityCheck(
            category="coverage", field=field, status="unknown", evidence=fact.evidence, trace=fact.trace,
            required=False if alternative else None,
            bypass="repository_branch" if alternative else "not_established",
            detail="仓库存在候选分支，尚未验证" if alternative else details.get(field, "无法静态确定该启动路径"),
            verification_hint="复核选定配置与分支条件")
    if fact.kind in {"backend", "default_backend"}:
        value = getattr(device, field) if field in {"cuda", "mps"} else None
        source = device.evidence.get(field, f"device.{field}")
        detail = "选定路径要求 PyTorch 后端 " + field
    else:
        value = device.pytorch if field == "torch" else device.modules.get(field)
        source = device.evidence.get("pytorch" if field == "torch" else "modules", "device.pytorch" if field == "torch" else f"device.modules.{field}")
        detail = "启动路径无条件导入 " + field
    check = FeasibilityCheck(
        category="software", field=field, evidence=fact.evidence, trace=fact.trace, detail=detail,
        status={True: "met", False: "unmet", None: "unknown"}[value],
        observed=str(value) if value is not None else None, device_evidence=source,
        verification_hint="核对目标解释器的实测结果" if value is None else None)
    if fact.kind == "default_backend":
        check.route_mode = "default"
        check.selected_backend = field
        check.bypass = "repository_branch"
        option = fact.cpu_option or "--device cpu"
        check.detail = f"当前入口默认使用 CUDA。仓库提供 {option} 分支，需另行验证。"
        check.cost = "需重新评估 CPU 路径的依赖、耗时和内存"
    if fact.kind == "backend" and field == "cuda" and value is False and device.mps is True:
        check.porting_suggestion = "未经验证的移植建议：评估改用 MPS，不能直接替代强制 CUDA 调用"
        check.cost = "需修改设备选择、检查算子兼容性并重新验证结果"
    return check


def evaluate_feasibility(
    profile: RepositoryProfile,
    resolution: ArtifactResolution,
    devices: list[EnvironmentProfile],
    *,
    artifact_device: str | None = None,
    requirements_manifest: RequirementsManifest | None = None,
) -> FeasibilityReport:
    dag = resolution.remaining_dag
    if (dag.repository_url, dag.commit) != (profile.repository_url, profile.commit):
        raise ValueError("Repository report and artifact resolution must match")
    if profile.startup:
        original = {s.stage_id: s for s in analyze_stages(profile).stages}
        for stage in dag.stages:
            if stage != original.get(stage.stage_id):
                raise ValueError("Selected stage differs from the analyzed entrypoint or inputs")
    stage_ids = {stage.stage_id for stage in dag.stages}
    if any(target not in stage_ids for target in resolution.target_stages):
        raise ValueError("Target stage is absent from the remaining DAG")
    device_ids = {device.device_id for device in devices}
    if len(device_ids) != len(devices):
        raise ValueError("Duplicate device IDs")
    if artifact_device is not None and artifact_device not in device_ids:
        raise ValueError("Artifact verification device is absent from the environment profiles")

    # Rebuild the target closure once without reading the artifact owner's filesystem.
    # Only the owner may use the reduced plan or the associated verification results.
    baseline = resolution
    if resolution.skipped_stages and (artifact_device is None or len(devices) > 1):
        baseline = resolve_artifacts(profile, analyze_stages(profile), resolution.target_stages)
    shared_dag = baseline.remaining_dag
    requirements = stage_requirements(profile, shared_dag, requirements_manifest)
    by_stage = {item.stage_id: item for item in requirements}
    results = []
    for device in devices:
        owns_evidence = device.device_id == artifact_device
        plan = resolution if owns_evidence else baseline
        active = plan.remaining_dag
        output = plan.neuronet_output if owns_evidence else None
        inputs_from_retained_stages = {(edge.consumer, edge.artifact) for edge in active.dependencies}
        external_checks = {(r.consumer, r.input_path): r for r in plan.checks} if owns_evidence else {}
        stage_results = []
        repo_checks = repository_checks(profile, device)
        for stage in active.stages:
            stage_requirement = by_stage[stage.stage_id]
            checks = []
            if stage.evidence.commit != profile.commit:
                raise ValueError("Stage evidence commit mismatch")
            for fact in profile.startup.get(stage.stage_id, []):
                if fact.evidence.commit != profile.commit:
                    raise ValueError("Startup evidence commit mismatch")
                if fact.kind not in {"input", "checkpoint_output"}:
                    checks.append(startup_check(fact, device))
            gpu_requirements = []
            for requirement in stage_requirement.requirements:
                if requirement.metric == "software_version":
                    checks.append(compare_software(requirement, device))
                elif requirement.metric in GPU_METRICS:
                    gpu_requirements.append(requirement)
                else:
                    checks.append(compare_hardware(requirement, device))
            if gpu_requirements:
                checks.append(compare_gpus(gpu_requirements, device))

            for item in stage.inputs:
                key = (stage.stage_id, item.path)
                if key in inputs_from_retained_stages:
                    continue
                result = external_checks.get(key)
                check = artifact_check(stage.stage_id, item.path, item.evidence, result, output)
                for fact in profile.startup.get(stage.stage_id, []):
                    if fact.kind == "input" and fact.value == item.path and fact.evidence == item.evidence:
                        check.trace.extend(fact.trace)
                check.known_issue = "仅检查文件和兼容性摘要，未尝试加载或验证模型输出"
                if check.status == "met" and any(
                    edge.consumer == stage.stage_id and edge.artifact == item.path
                    for edge in plan.satisfied_dependencies
                ):
                    check.bypass = "verified_input"
                    check.cost = "复用已校验文件，跳过对应上游阶段，仍需加载验证"
                checks.append(check)
            if stage_requirement.coverage_evidence is None:
                checks.append(FeasibilityCheck(
                    category="coverage", field="stage_requirements", status="unknown",
                    detail="Complete minimum requirements for this stage have not been established",
                    verification_hint="Obtain a stage-specific requirements list or use an observed run to establish coverage",
                    evidence=stage.evidence,
                ))
            else:
                checks.append(FeasibilityCheck(
                    category="coverage", field="stage_requirements", status="met",
                    detail="A reviewed requirement list covers this stage",
                    evidence=stage_requirement.coverage_evidence,
                ))
            if stage.uses_python:
                checks.extend(check for check in repo_checks if check.status == "unknown" and not check.requirements)
            for check in checks:
                if check.requirements and not check.evidence:
                    check.evidence = check.requirements[0].evidence
                if check.requirements and not check.device_evidence:
                    check.device_evidence = ("device.software." if check.category == "software" else "device.") + check.field
                if not check.known_issue and check.status != "met":
                    check.known_issue = check.detail
            stage_results.append(StageEvaluation(stage_id=stage.stage_id, outcome=outcome(checks), checks=checks))
        combined = outcome([check for stage in stage_results for check in stage.checks])
        results.append(DeviceEvaluation(device_id=device.device_id, observed_at=device.observed_at, outcome=combined,
                                        skipped_stages=plan.skipped_stages, neuronet_output=output,
                                        stages=stage_results, repository_checks=repo_checks))

    # The shared graph covers all devices. Legacy shared requirements describe
    # only stages common to every plan. Device checks carry their own constraints.
    common = set.intersection(*(set(d.retained_stages) for d in results)) if results else set(by_stage)
    return FeasibilityReport(
        repository_url=profile.repository_url, commit=profile.commit, target_stages=resolution.target_stages,
        neuronet_output=resolution.neuronet_output if artifact_device and len(devices) == 1 else None,
        artifact_device=artifact_device, skipped_stages=baseline.skipped_stages,
        remaining_dag=shared_dag, stage_requirements=[r for r in requirements if r.stage_id in common], devices=results,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Assess a reproduction plan on existing devices",
        epilog=("A requirements manifest contains repository_url, commit and stages. Each stage names its stage_id, "
                "requirements and optional coverage_evidence for a reviewed complete requirement list."),
    )
    parser.add_argument("report", type=Path, help="RepositoryProfile JSON")
    parser.add_argument("profiles", type=Path, help="Directory containing saved EnvironmentProfiles")
    parser.add_argument("--target", action="append", help="Stage ID (otherwise use V0.3 targets or all stages)")
    parser.add_argument("--artifacts", type=Path, help="Optional ArtifactResolution JSON")
    parser.add_argument("--artifact-device", help="Device ID where the artifact resolution inspected local files")
    parser.add_argument("--requirements", type=Path, help="Optional reviewed RequirementsManifest JSON")
    args = parser.parse_args()
    try:
        profile = RepositoryProfile.model_validate_json(args.report.read_bytes())
        devices = load_environments(args.profiles)
        if args.artifacts:
            resolution = ArtifactResolution.model_validate_json(args.artifacts.read_bytes())
            if args.target and args.target != resolution.target_stages:
                raise ValueError("Selected targets differ from the V0.3 resolution")
        else:
            resolution = resolve_artifacts(profile, analyze_stages(profile), args.target)
        manifest = RequirementsManifest.model_validate_json(args.requirements.read_bytes()) if args.requirements else None
        report = evaluate_feasibility(
            profile, resolution, devices, artifact_device=args.artifact_device, requirements_manifest=manifest,
        )
        print(report.model_dump_json(indent=2))
    except (ValueError, OSError) as error:
        parser.exit(1, f"RepoPilot: {error}\n")


if __name__ == "__main__":
    main()
