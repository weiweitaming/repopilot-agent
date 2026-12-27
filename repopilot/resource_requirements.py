"""Extract explicit, stage-scoped requirements from repository evidence."""
from decimal import Decimal, ROUND_CEILING
import re

from packaging.requirements import InvalidRequirement, Requirement as PackageRequirement
from pydantic import ValidationError

from .feasibility_models import Requirement, RequirementsManifest, StageRequirements
from .models import Finding, RepositoryProfile
from .stage_models import ReproductionDAG


HARDWARE_LABELS = {
    "physical cpu cores": "physical_cores", "logical cpus": "logical_cpus",
    "ram": "ram_bytes", "system memory": "ram_bytes",
    "free disk space": "disk_available_bytes", "disk space": "disk_available_bytes",
    "gpus": "gpu_count", "gpu count": "gpu_count", "vram": "vram_per_gpu_bytes",
    "gpu memory": "vram_per_gpu_bytes",
}
UNITS = {"mb": 10**6, "gb": 10**9, "tb": 10**12, "mib": 2**20, "gib": 2**30, "tib": 2**40}
NUMERIC = r"(\d+(?:\.\d+)?)\s*(mib|gib|tib|mb|gb|tb)?"
MINIMUM = re.compile(r"^minimum\s+([a-z ]+?)\s*:\s*" + NUMERIC + r"(\s+per gpu)?$", re.I)
AT_LEAST = re.compile(r"^requires?\s+at least\s+" + NUMERIC + r"\s+(?:of\s+)?([a-z ]+?)$", re.I)
VENDOR = re.compile(r"^requires?\s+(?:an?\s+)?(nvidia|amd|apple|intel)\s+gpus?$", re.I)
SOFTWARE = {
    "python": "python", "pytorch": "pytorch", "tensorflow": "tensorflow",
    "cuda toolkit": "cuda_toolkit", "conda": "conda", "cmake": "cmake",
}
VERSION = re.compile(
    r"^requires?\s+(" + "|".join(SOFTWARE) + r")\s+([<>=!~][\w.*+!,<>=~ -]+)$", re.I
)


def parse_requirement(finding: Finding) -> Requirement | None:
    # Whole-line forms keep conditional examples and descriptive numbers as reference evidence.
    line = finding.value.replace("**", "").strip(" \x60").lstrip("-* ").rstrip(".")
    minimum = MINIMUM.fullmatch(line)
    at_least = AT_LEAST.fullmatch(line)
    if minimum or at_least:
        if minimum:
            label, amount, unit, per_gpu = minimum.groups()
        else:
            amount, unit, label = at_least.groups()
            per_gpu = None
        metric = HARDWARE_LABELS.get(label.lower())
        if metric is None:
            return None
        if per_gpu and metric != "vram_per_gpu_bytes":
            return None
        if metric.endswith("_bytes") != (unit is not None):
            return None
        if not unit and "." in amount:
            return None
        scale = UNITS[unit.lower()] if unit else 1
        threshold = int((Decimal(amount) * scale).to_integral_value(rounding=ROUND_CEILING))
        if threshold <= 0:
            return None
        return Requirement(metric=metric, minimum=threshold, basis="documented_minimum",
                           evidence=finding.evidence)

    vendor = VENDOR.fullmatch(line)
    if vendor:
        return Requirement(metric="gpu_vendor", vendor=vendor[1].lower(),
                           basis="declared_requirement", evidence=finding.evidence)
    software = VERSION.fullmatch(line)
    if software:
        try:
            return Requirement(metric="software_version", software=SOFTWARE[software[1].lower()],
                               specifier=software[2], basis="declared_requirement", evidence=finding.evidence)
        except ValidationError:
            return None
    return None


def repository_python(profile: RepositoryProfile) -> list[Finding]:
    candidates = [
        finding for finding in profile.findings
        if finding.kind == "python" and finding.scope == "runtime"
        and finding.evidence.path in {"pyproject.toml", "setup.py"}
    ]
    pyproject = [finding for finding in candidates if finding.evidence.path == "pyproject.toml"]
    return pyproject or candidates


def stage_requirements(
    profile: RepositoryProfile, dag: ReproductionDAG, manifest: RequirementsManifest | None,
) -> list[StageRequirements]:
    reviewed = {}
    if manifest is not None:
        if (manifest.repository_url, manifest.commit) != (profile.repository_url, profile.commit):
            raise ValueError("Requirements manifest must match the repository URL and commit")
        active = {stage.stage_id for stage in dag.stages}
        for item in manifest.stages:
            if item.stage_id not in active or item.stage_id in reviewed:
                raise ValueError(f"Invalid or duplicate active stage in requirements: {item.stage_id}")
            evidence = [requirement.evidence for requirement in item.requirements]
            if item.coverage_evidence:
                evidence.append(item.coverage_evidence)
            if any(source.commit != profile.commit or not source.text.strip() for source in evidence):
                raise ValueError(f"Requirements evidence must refer to the analyzed commit: {item.stage_id}")
            reviewed[item.stage_id] = item

    result = []
    for stage in dag.stages:
        requirements = []
        references = []
        for finding in stage.resource_evidence:
            if finding.evidence.commit != dag.commit:
                raise ValueError(f"Stage resource evidence comes from another commit: {stage.stage_id}")
            requirement = None
            if finding.kind in {"hardware", "software"}:
                requirement = parse_requirement(finding)
            if requirement is None:
                if finding not in references:
                    references.append(finding)
            elif requirement not in requirements:
                requirements.append(requirement)
        review = reviewed.get(stage.stage_id)
        if review:
            for requirement in review.requirements:
                if requirement not in requirements:
                    requirements.append(requirement)
        if stage.uses_python:
            imported = {fact.value for fact in profile.startup.get(stage.stage_id, []) if fact.kind == "module"}
            for finding in profile.findings:
                if finding.kind != "dependency" or finding.evidence.path not in {"pyproject.toml", "requirements.txt", "setup.py"}:
                    continue
                if finding.scope not in {"runtime", "requirements_file"}:
                    continue
                try:
                    package = PackageRequirement(finding.value)
                except InvalidRequirement:
                    continue
                name = package.name.lower().replace("-", "_")
                if name not in imported or not package.specifier or package.marker:
                    continue
                requirements.append(Requirement(
                    metric="software_version", software="pytorch" if name == "torch" else name,
                    specifier=str(package.specifier), evidence=finding.evidence, basis="declared_requirement",
                ))
            for finding in repository_python(profile):
                try:
                    requirement = Requirement(
                        metric="software_version", software="python", specifier=finding.value,
                        evidence=finding.evidence, basis="declared_requirement",
                    )
                except ValidationError:
                    references.append(finding)
                else:
                    if requirement not in requirements:
                        requirements.append(requirement)
        result.append(StageRequirements(
            stage_id=stage.stage_id, requirements=requirements, reference_evidence=references,
            coverage_evidence=review.coverage_evidence if review else None,
        ))
    return result
