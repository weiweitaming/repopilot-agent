"""Build a reproduction DAG from the static evidence in a RepositoryProfile."""
import argparse
from collections import defaultdict
from pathlib import Path, PurePosixPath
import re
import shlex

from .training_evidence import training_mode
from .models import Finding, RepositoryProfile
from .stage_models import ArtifactReference, ReproductionDAG, ReproductionStage, StageDependency, StageKind


STAGE_WORDS: dict[StageKind, re.Pattern] = {
    "data_acquisition": re.compile(r"\b(?:download|fetch) (?:\w+ )?(?:data|dataset)\b|下载数据"),
    "data_preparation": re.compile(r"\b(?:preprocess(?:ing)?|prepare|preparation|create input files)\b|数据预处理|数据准备"),
    "precomputation": re.compile(r"\b(?:precompute|feature extraction|extract features|encode latents)\b|特征提取|预计算"),
    "training": re.compile(r"\b(?:train(?:ing)?|fine tune|fine tuning|finetune|finetuning)\b|训练|微调"),
    "weight_acquisition": re.compile(r"\b(?:download|fetch) (?:\w+ )?(?:weights|checkpoints)\b|下载权重"),
    "inference": re.compile(r"\b(?:infer(?:ence)?|predict(?:ion)?|sample|sampling)\b|推理"),
    "evaluation": re.compile(r"\b(?:eval(?:uate|uation)?|benchmark|validate)\b|评测|评估"),
}
SHELL_SYNTAX = re.compile(r"[\x60$;&|<>*?\[\]{}]")
# Single quotes protect all metacharacters. Double quotes still allow shell expansion.
LITERAL_COMMAND = re.compile(
    r"""(?:[^'"\\\x60$;&|<>*?\[\]{}()#\r\n]|\\[^\r\n]|'[^'\r\n]*'|"(?:[^"\\\x60$\r\n]|\\[^\r\n])*")*(?:#[^\r\n]*)?"""
)
CONSOLE_USAGE = re.compile(r"(?:[$>]\s+)?(?:uv\s+run\s+)?([\w.-]+)\s+(\[OPTIONS\]|--help|-h)")
INPUT_OPTIONS = {
    "--input", "--input-file", "--input-dir", "--data-dir", "--data-path", "--dataset-path",
    "--features", "--features-path", "--resume-from", "--model-path",
}
OUTPUT_OPTIONS = {"--output", "--output-file", "--output-dir", "--save-path", "--save-dir"}
RESOURCE_KINDS = {"hardware", "software", "dataset", "weights", "configuration"}


def stage_types(value: str) -> set[StageKind]:
    words = re.sub(r"[_-]+", " ", value.lower())
    return {kind for kind, pattern in STAGE_WORDS.items() if pattern.search(words)}


def script_subtasks(stem):
    words = re.sub(r"[_-]+", " ", stem.lower())
    patterns = {"预训练": r"pre ?train(?:ing)?", "微调": r"fine ?tun(?:e|ing)",
                "蒸馏": r"distill(?:ation|ing)?"}
    return {key for key, pattern in patterns.items() if re.search(r"\b" + pattern + r"\b", words)}


def script_types(stem):
    roles = stage_types(stem)
    if not roles and script_subtasks(stem):
        roles.add("training")
    return roles


def repo_path(value: str) -> str | None:
    path = PurePosixPath(value)
    if not path.parts or path.is_absolute() or ".." in path.parts or ":" in value:
        return None
    if SHELL_SYNTAX.search(value) or "\\" in value:
        return None
    return path.as_posix()


def multi_process_job(command: str | None) -> bool:
    """Use explicit process counts or a node count paired with scheduler resources."""
    if not command:
        return False
    tokens = shlex.split(command, comments=True)
    if '--' in tokens:
        tokens = tokens[:tokens.index('--')]
    counts = {}
    for i, token in enumerate(tokens):
        flag, sep, value = token.partition('=')
        if not sep and i + 1 < len(tokens):
            value = tokens[i + 1]
        if flag.startswith('--') and re.fullmatch(r'[0-9]{1,9}', value):
            counts[flag.replace('_', '-')] = int(value)
    if any(counts.get(k, 0) > 1 for k in ('--world-size', '--nproc-per-node', '--nnodes', '--ntasks')):
        return True
    resources = {'--ngpus', '--gpus-per-node', '--tasks-per-node', '--ntasks-per-node'}
    return bool(resources.intersection(counts)) and max(counts.get('--nodes', 0), counts.get('--num-nodes', 0)) > 1


def distributed_launcher(command: str | None) -> bool:
    """Exclude launchers and explicit multi-process jobs from single-process requests."""
    return uses_launcher(command) or multi_process_job(command)


def uses_launcher(command: str | None) -> bool:
    if not command:
        return False
    tokens = shlex.split(command.strip().removeprefix("$ ").removeprefix("> "), comments=True)
    if tokens[:2] == ["uv", "run"]:
        tokens = tokens[2:]
    return (tokens[:1] == ["torchrun"] or tokens[:2] == ["accelerate", "launch"]
            or (len(tokens) >= 3 and tokens[1] == "-m"
                and tokens[2] in {"torch.distributed.launch", "torch.distributed.run"}))


def direct_python(command: str) -> bool:
    return bool(re.match(r"^(?:[$>]\s*)?\./[\w/.-]+\.py(?:\s|$)", command.strip()))


def parse_command(command: str) -> tuple[str, list[str]] | None:
    line = command.strip()
    if line.startswith(("$ ", "> ")):
        line = line[2:].lstrip()
    # Accept documented numeric dimensions only in --size. Never expand shell globs.
    guarded = re.sub(r"(?<!\S)(--size(?:=|\s+)\d{1,5})\*(\d{1,5})(?=\s|$)", r"\1x\2", line)
    if not LITERAL_COMMAND.fullmatch(guarded):
        return None
    try:
        tokens = shlex.split(line, comments=True)
    except ValueError:
        return None
    if tokens[:2] in (["uv", "run"], ["accelerate", "launch"]):
        tokens = tokens[2:] if tokens[0] == "uv" else ["torchrun", *tokens[2:]]
    if not tokens:
        return None
    executable, *args = tokens
    if executable == "pytest":
        return "pytest", args
    if executable.startswith("./") and executable.endswith((".sh", ".py")):
        target = repo_path(executable)
        return (target, args) if target else None
    if (re.fullmatch(r"python(?:3(?:\.\d+)?)?", executable) and len(args) >= 2
            and args[0] == "-m" and args[1] in {"torch.distributed.launch", "torch.distributed.run"}):
        executable, args = "torchrun", args[2:]
    if re.fullmatch(r"python(?:3(?:\.\d+)?)?", executable) and args[:1] == ["-m"]:
        if len(args) >= 2 and args[1] in {"pytest", "unittest"}:
            return args[1], args[2:]
        if len(args) >= 2 and re.fullmatch(r"[\w.]+", args[1]) and all(args[1].split(".")):
            return args[1].replace(".", "/") + ".py", args[2:]
        return None
    if not re.fullmatch(r"python(?:3(?:\.\d+)?)?|bash|sh|torchrun", executable):
        return None
    for index, arg in enumerate(args):
        if not arg.startswith("-") and arg.endswith((".py", ".sh")):
            # Launcher options may precede the script. Other invocations require the script first.
            if index and executable != "torchrun":
                return None
            target = repo_path(arg)
            return (target, args[index + 1:]) if target else None
    return None


def artifact_references(args: list[str], finding: Finding, kind: StageKind):
    inputs, outputs = [], []
    input_options = INPUT_OPTIONS
    if kind in {"inference", "evaluation"}:
        input_options = INPUT_OPTIONS | {"--checkpoint", "--checkpoint-path", "--weights", "--ckpt-dir"}
    for index, arg in enumerate(args):
        if arg == "--":
            break
        option, equals, value = arg.partition("=")
        option = option.replace("_", "-")
        if option not in input_options | OUTPUT_OPTIONS:
            continue
        if not equals and index + 1 < len(args):
            value = args[index + 1]
        path = repo_path(value)
        if path and not value.startswith("-"):
            reference = ArtifactReference(path=path, option=option, evidence=finding.evidence)
            (outputs if option in OUTPUT_OPTIONS else inputs).append(reference)
    return inputs, outputs


def find_stages(profile: RepositoryProfile) -> tuple[list[ReproductionStage], dict[str, Finding]]:
    stages = []
    sources = {}
    documented_targets = set()
    inferred = {f.evidence.path: f.value for f in profile.findings
                if f.kind == "entrypoint" and f.scope == "script_role" and f.value in {"training", "inference"}}
    direct_roles = {f.evidence.path: f.value for f in profile.findings
                    if f.kind == "entrypoint" and f.scope == "direct_role"}
    seen_commands = set()
    examples = defaultdict(list)
    console_scripts = {
        finding.value.partition(" = ")[0]
        for finding in profile.findings
        if finding.kind == "entrypoint" and finding.scope == "console_script"
    }
    for finding in profile.findings:
        if finding.kind != "command" or finding.scope != "readme":
            continue
        usage = CONSOLE_USAGE.fullmatch(finding.value.strip())
        if usage and usage[1] in console_scripts:
            target, option = usage.groups()
            args = [option]
            local_target = target
            roles = {"smoke_test"}
            discovery = "console_usage"
        else:
            parsed = parse_command(finding.value)
            if parsed is None:
                continue
            target, args = parsed
            doc_dir = PurePosixPath(finding.evidence.path).parent
            local_target = target if target in {"pytest", "unittest"} else (doc_dir / target).as_posix()
            key = f"command:{finding.evidence.path}:{finding.evidence.line_start}"
            local_target = profile.command_paths.get(key, local_target)
            if local_target is None:
                continue
            if not doc_dir.parts and target.endswith(".py") and not distributed_launcher(finding.value):
                examples[local_target].append((finding, args))
            roles = script_types(PurePosixPath(target).stem)
            if PurePosixPath(target).name == "generate.py" and "--task" in args:
                tasks = args[args.index("--task") + 1:][:1]
                if tasks and tasks[0].startswith(("t2v-", "i2v-", "t2i-")):
                    roles = {"inference"}
            if PurePosixPath(target).name == "generate.py":
                options = {arg.partition("=")[0] for arg in args}
                if "--network" in options and options.intersection({"--seeds", "--projected-w"}):
                    roles = {"inference"}
            if target in {"pytest", "unittest"}:
                roles = {"smoke_test"}
            if {"--eval-only", "--eval_only", "--eval-only=true", "--eval_only=true"}.intersection(args):
                roles = {"evaluation"}
            if direct_python(finding.value) and "--eval" in args and local_target in direct_roles:
                roles = {"evaluation"}
            if not roles and finding.section:
                roles = stage_types(finding.section.text)
            if not roles and local_target in inferred:
                roles = {inferred[local_target]}
            if not roles and direct_python(finding.value) and local_target in direct_roles:
                roles = {direct_roles[local_target]}
            if roles == {"training"} and not training_mode(args):
                continue
            discovery = "documented_command"
        key = (finding.evidence.path, target, tuple(args))
        if len(roles) != 1 or key in seen_commands:
            continue
        kind = next(iter(roles))
        stage_id = f"command:{finding.evidence.path}:{finding.evidence.line_start}"
        inputs, outputs = artifact_references(args, finding, kind)
        stages.append(ReproductionStage(
            stage_id=stage_id, kind=kind, entrypoint=local_target,
            discovery=discovery, command=finding.value,
            evidence=finding.evidence, section=finding.section, inputs=inputs, outputs=outputs,
        ))
        sources[stage_id] = finding
        seen_commands.add(key)
        documented_targets.add(local_target)

    for finding in profile.findings:
        if finding.kind == "entrypoint" and finding.scope == "training_template":
            path = finding.value
            if path not in documented_targets:
                stage_id = f"template:{finding.evidence.path}:{finding.evidence.line_start}"
                stages.append(ReproductionStage(stage_id=stage_id, kind="training", entrypoint=path,
                    discovery="script_entrypoint", evidence=finding.evidence, section=finding.section))
                sources[stage_id] = finding
                documented_targets.add(path)
    for finding in profile.findings:
        if finding.kind == "entrypoint" and finding.scope in {"model_candidate", "single_process_candidate"}:
            path = finding.evidence.path
            reviewed = finding.scope == "single_process_candidate"
            if (reviewed or path not in documented_targets) and finding.value in {"training", "inference", "evaluation"}:
                stage_id = f"candidate:{path}"
                stages.append(ReproductionStage(stage_id=stage_id, kind=finding.value, entrypoint=path,
                                                discovery="model_candidate", evidence=finding.evidence))
                if finding.value == "inference" and path not in documented_targets and len(examples[path]) == 1:
                    example, tokens = examples[path][0]
                    # A model identifier is not necessarily a file. Only expose a documented local checkpoint.
                    flags = [i for i, t in enumerate(tokens) if t.partition("=")[0] == "--model"]
                    if len(flags) == 1 and "--" not in tokens:
                        i = flags[0]
                        _, eq, value = tokens[i].partition("=")
                        if not eq and i + 1 < len(tokens):
                            value = tokens[i + 1]
                        if (repo_path(value) and not value.startswith("-")
                                and value.endswith((".pt", ".pth", ".ckpt", ".safetensors"))):
                            stages[-1].command = example.value
                            stages[-1].inputs.append(ArtifactReference(path=repo_path(value), option="--model",
                                                                        evidence=example.evidence))
                sources[stage_id] = finding
                documented_targets.add(path)
            continue
        if finding.kind != "entrypoint" or finding.scope != "script":
            continue
        path = finding.evidence.path
        roles = script_types(PurePosixPath(path).stem)
        if not roles and path in inferred:
            roles = {inferred[path]}
        if len(roles) == 1 and path not in documented_targets:
            stage_id = f"script:{path}"
            stages.append(ReproductionStage(
                stage_id=stage_id, kind=next(iter(roles)), entrypoint=path,
                discovery="script_entrypoint", evidence=finding.evidence,
            ))
            sources[stage_id] = finding
            documented_targets.add(path)
    for stage in stages:
        for fact in profile.startup.get(stage.stage_id, []):
            if fact.evidence.commit != profile.commit:
                raise ValueError("Startup evidence commit mismatch")
            if fact.kind == "checkpoint_output" and stage.kind == "training":
                stage.outputs.append(ArtifactReference(path=fact.value, option="torch.save",
                                                       evidence=stage.evidence, save_evidence=fact.evidence))
            if fact.kind == "input" and fact.value not in {item.path for item in stage.inputs}:
                stage.inputs.append(ArtifactReference(path=fact.value, option=fact.input_option or "torch.load", evidence=fact.evidence))
    return stages, sources


def assign_resources(dag: ReproductionDAG, profile: RepositoryProfile, sources: dict[str, Finding]):
    by_script = defaultdict(list)
    by_section = defaultdict(list)
    by_document = defaultdict(list)
    for stage in dag.stages:
        source = sources[stage.stage_id]
        by_script[stage.entrypoint].append(stage)
        if stage.discovery != "script_entrypoint":
            by_document[stage.evidence.path].append(stage)
        if source.section:
            by_section[(source.section.path, source.section.line_start)].append(stage)
    for finding in profile.findings:
        if finding.kind not in RESOURCE_KINDS:
            continue
        if finding.scope == "script":
            candidates = by_script[finding.evidence.path]
        elif finding.scope == "readme" and finding.section:
            candidates = by_section[(finding.section.path, finding.section.line_start)]
        elif finding.scope == "readme":
            candidates = by_document[finding.evidence.path]
        else:
            candidates = []
        roles = stage_types(finding.value)
        if roles:
            candidates = [stage for stage in candidates if stage.kind in roles]
        elif finding.scope == "readme" and not finding.section:
            candidates = [stage for stage in candidates if
                          stage.evidence.line_start <= finding.evidence.line_start <= stage.evidence.line_end]
        if len(candidates) == 1:
            candidates[0].resource_evidence.append(finding)
        else:
            dag.unassigned_resource_evidence.append(finding)


def find_dependencies(dag: ReproductionDAG):
    producers = defaultdict(dict)
    for stage in dag.stages:
        for output in stage.outputs:
            producers[(output.evidence.path, output.path)][stage.stage_id] = output

    candidates = {}
    for stage in dag.stages:
        for item in stage.inputs:
            matches = producers[(item.evidence.path, item.path)]
            if len(matches) > 1:
                message = f"{stage.stage_id}: multiple outputs match {item.path}"
                if message not in dag.warnings:
                    dag.warnings.append(message)
                continue
            if len(matches) == 1:
                producer, output = next(iter(matches.items()))
                if producer != stage.stage_id:
                    candidates[(producer, stage.stage_id, item.path)] = StageDependency(
                        producer=producer, consumer=stage.stage_id, artifact=item.path,
                        save_evidence=output.save_evidence,
                        output_evidence=output.evidence, input_evidence=item.evidence,
                    )

    successors = defaultdict(set)
    for edge in candidates.values():
        successors[edge.producer].add(edge.consumer)
    for edge in candidates.values():
        if connects(successors, edge.consumer, edge.producer):
            dag.warnings.append(f"Cycle detected for {edge.artifact}: {edge.producer} -> {edge.consumer}")
        else:
            dag.dependencies.append(edge)


def connects(successors, start: str, end: str) -> bool:
    pending = [start]
    visited = set()
    while pending:
        stage = pending.pop()
        if stage == end:
            return True
        if stage not in visited:
            visited.add(stage)
            pending.extend(successors[stage] - visited)
    return False


def analyze_stages(profile: RepositoryProfile) -> ReproductionDAG:
    for finding in profile.findings:
        if finding.evidence.commit != profile.commit or (
            finding.section is not None and finding.section.commit != profile.commit
        ):
            raise ValueError(f"Evidence commit differs from the repository commit: {finding.evidence.path}")
    stages, sources = find_stages(profile)
    dag = ReproductionDAG(repository_url=profile.repository_url, commit=profile.commit,
                          stages=stages, warnings=list(profile.warnings))
    assign_resources(dag, profile, sources)
    find_dependencies(dag)
    if not dag.stages:
        dag.warnings.append("No reproduction stages identified in the available evidence")
    elif len(dag.stages) > 1 and not dag.dependencies:
        dag.warnings.append("No artifact dependencies identified between the detected stages")
    return ReproductionDAG.model_validate(dag.model_dump())


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a reproduction DAG from a RepositoryProfile JSON file")
    parser.add_argument("report", type=Path, help="RepositoryProfile JSON from the repository analyzer")
    args = parser.parse_args()
    try:
        profile = RepositoryProfile.model_validate_json(args.report.read_bytes())
        print(analyze_stages(profile).model_dump_json(indent=2))
    except (ValueError, OSError) as error:
        parser.exit(1, f"RepoPilot: {error}\n")


if __name__ == "__main__":
    main()
