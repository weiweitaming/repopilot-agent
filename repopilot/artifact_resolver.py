"""Discover artifact leads and prune stages backed by verified local files."""
import argparse
from collections import defaultdict
from hashlib import file_digest
import os
from pathlib import Path, PurePosixPath
import re
from stat import S_ISREG
from urllib.parse import urlsplit

from .artifact_models import (
    ArtifactCandidate, ArtifactCheck, ArtifactInventory, ArtifactPin, ArtifactResolution,
)
from .models import RepositoryProfile
from .neuronet_output import verify_output
from .stage_analyzer import analyze_stages, repo_path
from .stage_models import ArtifactReference, ReproductionDAG, StageDependency


HTTP_LINK = re.compile(r"https?://[^\s<>]+")
WEIGHT_EXTENSIONS = {".pt", ".pth", ".ckpt", ".safetensors", ".onnx"}


def candidate_links(text: str, kind: str) -> list[str]:
    matches = []
    for match in HTTP_LINK.findall(text):
        url = match.rstrip(").,;]" + chr(96))
        try:
            parsed = urlsplit(url)
        except ValueError:
            continue
        if not parsed.hostname or parsed.username or parsed.password or parsed.query:
            continue
        if kind == "weights" and PurePosixPath(parsed.path).suffix in WEIGHT_EXTENSIONS:
            matches.append(url)
        elif kind == "dataset" and "/datasets/" in parsed.path:
            matches.append(url)
    return list(dict.fromkeys(matches))


def discover_artifacts(profile: RepositoryProfile, dag: ReproductionDAG) -> list[ArtifactCandidate]:
    candidates = {}
    for finding in profile.findings:
        if finding.kind not in {"weights", "dataset", "cache"}:
            continue
        links = candidate_links(finding.value, finding.kind)
        for url in links or [None]:
            version = re.search(r"/(?:resolve|releases/download)/([^/]+)/", url or "")
            item = ArtifactCandidate(
                kind=finding.kind, description=finding.value, source_url=url, evidence=finding.evidence,
                version=version.group(1) if version else None,
            )
            candidates[(item.kind, item.description, item.evidence.url, url)] = item
    for stage in dag.stages:
        for direction, references in (("input", stage.inputs), ("output", stage.outputs)):
            for reference in references:
                kind = "intermediate" if direction == "output" else "unknown"
                if reference.option in {"--features", "--features-path"}:
                    kind = "cache"
                elif PurePosixPath(reference.path).suffix.lower() in WEIGHT_EXTENSIONS:
                    kind = "weights"
                elif reference.option in {"--data-dir", "--data-path", "--dataset-path"}:
                    kind = "dataset"
                item = ArtifactCandidate(kind=kind, description=reference.path, evidence=reference.evidence)
                candidates[(item.kind, item.description, item.evidence.url, None)] = item
    return list(candidates.values())


def index_pins(dag: ReproductionDAG, inventory: ArtifactInventory | None):
    if inventory is None:
        return {}
    if (inventory.repository_url, inventory.commit) != (dag.repository_url, dag.commit):
        raise ValueError("Artifact inventory must match the DAG repository and commit")
    declared = {(stage.stage_id, item.path) for stage in dag.stages for item in stage.inputs}
    pins = {}
    for pin in inventory.pins:
        key = (pin.consumer, pin.input_path)
        if key not in declared or not pin.compatibility_source.strip():
            raise ValueError(f"Invalid artifact pin for {pin.consumer}: {pin.input_path}")
        if key in pins:
            raise ValueError(f"Duplicate artifact pin for {pin.consumer}: {pin.input_path}")
        pins[key] = pin
    return pins


def inspect_file(root: Path, relative_path: str, *, hash_file: bool) -> tuple[int, str | None]:
    if repo_path(relative_path) != relative_path:
        raise ValueError("Expected a normalized repository-relative input path")
    parts = PurePosixPath(relative_path).parts
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    directory = os.open(root, directory_flags)
    try:
        for part in parts[:-1]:
            child = os.open(part, directory_flags, dir_fd=directory)
            os.close(directory)
            directory = child
        info = os.stat(parts[-1], dir_fd=directory, follow_symlinks=False)
        if not S_ISREG(info.st_mode):
            raise ValueError("Artifact must be a regular file")
        if not hash_file:
            return info.st_size, None
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        with os.fdopen(os.open(parts[-1], flags, dir_fd=directory), "rb") as stream:
            before = os.fstat(stream.fileno())
            if not S_ISREG(before.st_mode):
                raise ValueError("Artifact must be a regular file")
            digest = file_digest(stream, "sha256").hexdigest()
            current = os.stat(parts[-1], dir_fd=directory, follow_symlinks=False)
            if any(
                getattr(before, attr) != getattr(current, attr)
                for attr in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
            ):
                raise ValueError("Artifact changed during verification")
            return current.st_size, digest
    finally:
        os.close(directory)


def check_input(consumer: str, item: ArtifactReference, pin: ArtifactPin | None, root: Path | None):
    fields = dict(consumer=consumer, input_path=item.path, evidence=item.evidence, pin=pin)
    if root is None:
        return ArtifactCheck(**fields, status="unverified", detail="No local artifact root supplied")
    try:
        size, observed = inspect_file(root, item.path, hash_file=pin is not None)
    except FileNotFoundError:
        return ArtifactCheck(**fields, status="missing", detail="Input file missing from the artifact root")
    except OSError as error:
        return ArtifactCheck(**fields, status="unverifiable", detail=f"Cannot read input file (errno {error.errno})")
    except ValueError as error:
        return ArtifactCheck(**fields, status="unverifiable", detail=str(error))

    if pin is None:
        return ArtifactCheck(**fields, size_bytes=size, status="unverified",
                             detail="File exists without a compatibility pin")
    if observed != pin.sha256.lower():
        return ArtifactCheck(**fields, size_bytes=size, observed_sha256=observed,
                             status="digest_mismatch", detail="File SHA-256 differs from the compatibility pin")
    return ArtifactCheck(**fields, size_bytes=size, observed_sha256=observed, status="verified",
                         detail="Local file SHA-256 matches the compatibility pin for this input")


def required_stages(targets: list[str], dependencies: list[StageDependency]) -> set[str]:
    upstream = defaultdict(set)
    for edge in dependencies:
        upstream[edge.consumer].add(edge.producer)
    pending = list(targets)
    required = set()
    while pending:
        stage = pending.pop()
        if stage not in required:
            required.add(stage)
            pending.extend(upstream[stage] - required)
    return required


def resolve_artifacts(
    profile: RepositoryProfile,
    dag: ReproductionDAG,
    targets: list[str] | None = None,
    *,
    inventory: ArtifactInventory | None = None,
    artifact_root: Path | None = None,
) -> ArtifactResolution:
    if (profile.repository_url, profile.commit) != (dag.repository_url, dag.commit):
        raise ValueError("RepositoryProfile and ReproductionDAG must match")
    stages = {stage.stage_id: stage for stage in dag.stages}
    targets = list(stages) if targets is None else list(dict.fromkeys(targets))
    if any(target not in stages for target in targets):
        raise ValueError("Target stage ID is absent from the DAG")
    if inventory is not None and artifact_root is None:
        raise ValueError("An artifact root is required with a local inventory")
    if artifact_root is not None:
        artifact_root = artifact_root.resolve(strict=True)
        if not artifact_root.is_dir():
            raise ValueError("Artifact root must be a directory")
    pins = index_pins(dag, inventory)

    baseline = required_stages(targets, dag.dependencies)
    checks = {}
    for stage in dag.stages:
        if stage.stage_id not in baseline:
            continue
        for item in stage.inputs:
            key = (stage.stage_id, item.path)
            if key not in checks:
                checks[key] = check_input(stage.stage_id, item, pins.get(key), artifact_root)

    output = None
    if dag.repository_url.rstrip("/").lower() == "https://github.com/usman548/neuronet-ad" and artifact_root:
        manifest = inventory.neuronet_output if inventory else None
        for stage in dag.stages:
            key = (stage.stage_id, "Output")
            if key not in checks or not any(i.option == "--data-dir" and i.path == "Output" for i in stage.inputs):
                continue
            # A regular file named Output must never stand in for the directory.
            check = checks[key]
            check.status = "unverified"
            check.detail = "Output 目录未核验，保留预处理"
            if stage.kind != "evaluation" or (manifest and manifest.consumer != stage.stage_id):
                continue
            weights = [checks[(stage.stage_id, i.path)] for i in stage.inputs
                       if i.option in {"--checkpoint", "--checkpoint-path"}]
            output = verify_output(artifact_root, stage.stage_id, manifest,
                                   weights[0] if len(weights) == 1 else None, inspect_file)
            if output.reusable:
                check.status = "verified"
                check.detail = "三视图、数据清单、类别映射及对应权重兼容性依据已核对"
            else:
                check.detail = "；".join(output.issues)

    verified = {key for key, check in checks.items() if check.status == "verified"}
    dependencies_without_verified_inputs = [
        edge for edge in dag.dependencies if (edge.consumer, edge.artifact) not in verified
    ]
    retained = required_stages(targets, dependencies_without_verified_inputs)
    # Keep the edge when its producer still runs, since it can write the same input.
    remaining = ReproductionDAG(
        repository_url=dag.repository_url, commit=dag.commit,
        stages=[stage for stage in dag.stages if stage.stage_id in retained],
        dependencies=[edge for edge in dag.dependencies if edge.consumer in retained and edge.producer in retained],
        warnings=dag.warnings, unassigned_resource_evidence=dag.unassigned_resource_evidence,
    )
    satisfied = [
        edge for edge in dag.dependencies
        if edge.consumer in retained and edge.producer not in retained and (edge.consumer, edge.artifact) in verified
    ]
    return ArtifactResolution(
        neuronet_output=output, target_stages=targets,
        candidates=discover_artifacts(profile, dag),
        checks=list(checks.values()),
        satisfied_dependencies=satisfied,
        skipped_stages=[stage_id for stage_id in stages if stage_id in baseline - retained],
        remaining_dag=remaining,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resolve artifact inputs in a reproduction DAG",
        epilog=("Inventory JSON contains repository_url, commit and pins. Each pin names a consumer stage "
                "ID, input_path, expected sha256 and compatibility_source. Paths are relative to artifact-root."),
    )
    parser.add_argument("report", type=Path, help="RepositoryProfile JSON")
    parser.add_argument("--dag", type=Path, help="ReproductionDAG JSON (default: analyze the repository report)")
    parser.add_argument("--target", action="append", help="Target stage ID. Repeat as needed (default: all stages).")
    parser.add_argument("--inventory", type=Path, help="Repository-specific artifact pins in JSON")
    parser.add_argument("--artifact-root", type=Path, help="Local working directory containing stage input paths")
    args = parser.parse_args()
    try:
        profile = RepositoryProfile.model_validate_json(args.report.read_bytes())
        dag = ReproductionDAG.model_validate_json(args.dag.read_bytes()) if args.dag else analyze_stages(profile)
        inventory = ArtifactInventory.model_validate_json(args.inventory.read_bytes()) if args.inventory else None
        resolution = resolve_artifacts(profile, dag, args.target, inventory=inventory, artifact_root=args.artifact_root)
        print(resolution.model_dump_json(indent=2))
    except (ValueError, OSError) as error:
        parser.exit(1, f"RepoPilot: {error}\n")


if __name__ == "__main__":
    main()
