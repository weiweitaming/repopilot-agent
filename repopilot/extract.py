"""Static declarations and contextual text mentions with GitHub line permalinks."""
import ast
import re
import tomllib
from pathlib import PurePosixPath
from urllib.parse import quote

import yaml
from packaging.requirements import InvalidRequirement, Requirement
from yaml.nodes import MappingNode, ScalarNode, SequenceNode

from .models import Evidence, Finding, RepositoryProfile


STAGE_SCRIPT = re.compile(
    r"(?:^|[_-])(train(?:ing)?|finetune|infer(?:ence)?|predict|eval(?:uate)?|test|"
    r"preprocess|prepare|download|install|setup|demo|main|sample|validate|finetuning|"
    r"benchmark|extract|encode)(?:[_-]|$)", re.I
)
MARKDOWN_HEADING = re.compile(r"^#{1,6}\s+")
COMMAND = re.compile(
    r"^(?:[$>]\s*)?(?:(?:python(?:3(?:\.\d+)?)?|pip[3]?|conda|torchrun|accelerate|"
    r"bash|sh|make|pytest|docker|git clone|uv run)\s+\S|pytest\s*$|\./[\w/.-]+\.(?:sh|py)(?:\s|$))", re.I
)
PATTERNS = {
    "weights": re.compile(r"\b(?:weights?|checkpoints?|pretrained|pre-trained|safetensors)\b|模型权重", re.I),
    "dataset": re.compile(r"\bdatasets?\b|huggingface\.co/datasets/|数据集", re.I),
    "cache": re.compile(r"\b(?:feature cache|cached features|precomputed features|cached latents|"
                        r"precomputed embeddings|processed dataset)\b|特征缓存|预计算特征", re.I),
    "hardware": re.compile(r"\b(?:GPUs?|[AH]100|VRAM|RAM|disk space|CPUs?|memory)\b|显卡|显存|内存|磁盘", re.I),
    "software": re.compile(r"\b(?:CUDA|cuDNN|NVIDIA driver|Python(?=\s*[\d<>=!~])|PyTorch|"
                           r"TensorFlow|CMake|Conda|ffmpeg)\b", re.I),
}


def category(path: str, *, include_subtasks=False) -> str | None:
    p = PurePosixPath(path.lower())
    if any(part in {".git", ".venv", "node_modules", "vendor", "site-packages"} for part in p.parts):
        return None
    if p.name.startswith("readme.") or p.name == "readme":
        return "readme"
    if p.name in {"pyproject.toml", "setup.py"}:
        return p.name
    if p.suffix in {".txt", ".in"} and (
        p.name.startswith(("requirements", "constraints")) or "requirements" in p.parts
    ):
        return "requirements"
    if p.name in {"environment.yml", "environment.yaml"}:
        return "conda"
    if p.name == "dockerfile" or p.name.startswith("dockerfile."):
        return "docker"
    if include_subtasks and p.suffix == ".py":
        from .stage_analyzer import script_subtasks
        if script_subtasks(p.stem):
            return "script"
    if p.suffix in {".py", ".sh"} and (STAGE_SCRIPT.search(p.stem) or "scripts" in p.parts or p.name == "__main__.py"):
        return "script"
    if p.suffix == ".py" and (p.name == "run.py" or "projects" in p.parts or "examples" in p.parts):
        return "generic_script"
    if p.suffix in {".yaml", ".yml", ".json", ".toml"} and (
        any(part.startswith("config") for part in p.parts) or p.stem in {"model", "params"}
    ):
        return "config"
    return None


def main_role(source):
    """Infer a role only from calls reachable from a Python main guard."""
    try:
        tree = ast.parse(source)
        guards = [n for n in tree.body if isinstance(n, ast.If)
                  and ast.unparse(n.test) == "__name__ == '__main__'"]
    except (SyntaxError, ValueError, RecursionError):
        return None
    if len(guards) != 1:
        return None
    functions = {n.name: n.body for n in tree.body if isinstance(n, ast.FunctionDef)}
    pending = list(guards[0].body)
    calls = {}
    trainers = set()
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name) and node.value.func.id == "Trainer"):
            trainers.update(t.id for t in node.targets if isinstance(t, ast.Name))
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                calls[func.id] = node.lineno
                pending.extend(functions.pop(func.id, ()))
            elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                calls[f"{func.value.id}.{func.attr}"] = node.lineno
        pending.extend(ast.iter_child_nodes(node))
    if "train" in calls and "optimizer.step" in calls:
        return "training", calls["optimizer.step"]
    for name in sorted(trainers):
        for method in ("run", "train", "fit"):
            if f"{name}.{method}" in calls:
                return "training", calls[f"{name}.{method}"]
    if "load_model" in calls and "model.forward" in calls and "train" not in calls:
        return "inference", calls["model.forward"]
    return None


class Extractor:
    def __init__(self, report: RepositoryProfile, path: str, content: str):
        self.report = report
        self.path = path
        self.content = content
        self.lines = content.split("\n")

    def evidence(self, start, end=None):
        end = end or start
        anchor = f"#L{start}" + (f"-L{end}" if end != start else "")
        url = f"{self.report.repository_url}/blob/{self.report.commit}/{quote(self.path)}{anchor}"
        return Evidence(path=self.path, line_start=start, line_end=end,
                        commit=self.report.commit, text="\n".join(self.lines[start-1:end]), url=url)

    def add(self, kind, value, start, end=None, *, scope="unspecified", basis="declaration", section=None):
        self.report.findings.append(Finding(kind=kind, value=value, scope=scope,
                                            basis=basis, evidence=self.evidence(start, end), section=section))

    def warn(self, detail):
        self.report.warnings.append(f"{self.path}: {detail}")

    def requirements(self):
        scope = "constraint" if "constraint" in PurePosixPath(self.path).name.lower() else "requirements_file"
        for n, line in enumerate(self.lines, 1):
            value = re.split(r"\s+#", line, maxsplit=1)[0].strip()
            if not value or value.startswith("#"):
                continue
            try:
                Requirement(value)
            except InvalidRequirement:
                self.warn(f"line {n}: include, option or non-PEP 508 requirement left unresolved")
            else:
                self.add("dependency", value, n, scope=scope)

    def pyproject(self):
        # Validate the document first. Read individual assignments to preserve source spans.
        try:
            tomllib.loads(self.content)
        except tomllib.TOMLDecodeError:
            self.warn("invalid TOML")
            return
        section = {}
        index = 0
        while index < len(self.lines):
            start = index
            line = self.lines[index].strip()
            index += 1
            if not line or line.startswith("#"):
                continue
            if line.startswith("["):
                section = tomllib.loads(line)
                if section == {"project": {}}:
                    self.add("project_type", "python_package", index, scope="packaging")
                continue
            while True:
                try:
                    assignment = tomllib.loads("\n".join(self.lines[start:index]))
                    break
                except tomllib.TOMLDecodeError:
                    if index == len(self.lines):
                        self.warn(f"unresolved TOML assignment at line {start+1}")
                        return
                    # Array elements can be long; retry at potential closing delimiters.
                    index += 1
                    while index < len(self.lines) and not any(
                        char in self.lines[index-1] for char in ("]", "}", '"""', "'''")
                    ):
                        index += 1
            for key, value in assignment.items():
                self.toml_value(section, key, value, start+1, index)

    def toml_value(self, section, key, value, start, end):
        if section == {"project": {}} and key == "requires-python" and isinstance(value, str):
            self.add("python", value, start, end, scope="runtime")
            return
        if section == {"project": {"scripts": {}}} and isinstance(value, str):
            self.add("entrypoint", f"{key} = {value}", start, end, scope="console_script")
            return
        if section == {"project": {}} and key == "dependencies":
            scope = "runtime"
        elif section == {"project": {"optional-dependencies": {}}}:
            scope = "optional:" + key
        elif section == {"build-system": {}} and key == "requires":
            scope = "build"
        else:
            return
        for item in value if isinstance(value, list) else []:
            if isinstance(item, str):
                matches = [n for n in range(start, end+1) if any(
                    q + item + q in self.lines[n-1].split("#", 1)[0] for q in ("'", '"')
                )]
                first, last = (matches[0], matches[0]) if len(matches) == 1 else (start, end)
                self.add("dependency", item, first, last, scope=scope)

    def setup(self):
        try:
            tree = ast.parse(self.content)
        except (ValueError, SyntaxError, RecursionError):
            self.warn("setup.py could not be parsed")
            return
        for call in ast.walk(tree):
            if not isinstance(call, ast.Call) or ast.unparse(call.func) not in {"setup", "setuptools.setup"}:
                continue
            for arg in call.keywords:
                if arg.arg not in {"install_requires", "python_requires", "setup_requires"}:
                    continue
                nodes = arg.value.elts if isinstance(arg.value, (ast.Tuple, ast.List)) else [arg.value]
                for node in nodes:
                    if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
                        self.warn(f"line {node.lineno}: dynamic {arg.arg}")
                        continue
                    kind = "python" if arg.arg == "python_requires" else "dependency"
                    scope = "build" if arg.arg == "setup_requires" else "runtime"
                    self.add(kind, node.value, node.lineno, node.end_lineno, scope=scope)

    def conda(self):
        try:
            root = yaml.compose(self.content, Loader=yaml.SafeLoader)
        except (yaml.YAMLError, RecursionError):
            self.warn("invalid environment YAML")
            return
        if not isinstance(root, MappingNode):
            self.warn("expected a Conda environment mapping")
            return
        for key, deps in root.value:
            if key.value != "dependencies" or not isinstance(deps, SequenceNode):
                continue
            for node in deps.value:
                if isinstance(node, ScalarNode):
                    self.add("dependency", node.value, node.start_mark.line + 1, scope="conda")
                elif isinstance(node, MappingNode):
                    for manager, items in node.value:
                        if manager.value == "pip" and isinstance(items, SequenceNode):
                            for item in items.value:
                                if isinstance(item, ScalarNode):
                                    self.add("dependency", item.value, item.start_mark.line + 1, scope="conda:pip")

    def scan(self, category_name):
        if category_name == "generic_script" or (category_name == "script" and PurePosixPath(self.path).name == "main.py"):
            role = main_role(self.content)
            if role:
                self.add("entrypoint", role[0], role[1], scope="script_role")
            if category_name == "generic_script":
                if not role:
                    return
                category_name = "script"
        if category_name == "requirements":
            self.requirements()
        elif category_name == "pyproject.toml":
            self.pyproject()
        elif category_name == "conda":
            self.conda()
        elif category_name == "setup.py":
            self.setup()
        else:
            self.scan_lines(category_name)

    def scan_lines(self, category_name):
        section = None
        command_end = 0
        fence = None
        for n, line in enumerate(self.lines, 1):
            value = line.strip()
            if category_name == "readme" and value.startswith((chr(96) * 3, "~~~")):
                marker = value[0]
                if fence is None or fence == marker:
                    fence = None if fence else marker
                    continue
            if category_name == "readme" and fence is None and MARKDOWN_HEADING.match(value):
                section = self.evidence(n)
                continue
            value = value.strip(chr(96))
            if not value:
                continue
            if n > command_end and COMMAND.match(value):
                command_end = n
                pieces = [value]
                while pieces[-1].endswith("\\") and command_end < len(self.lines):
                    if fence and self.lines[command_end].strip() == fence * 3:
                        break  # Preserve the incomplete command, never consume the closing fence.
                    pieces[-1] = pieces[-1][:-1].rstrip()
                    pieces.append(self.lines[command_end].strip())
                    command_end += 1
                self.add("command", " ".join(pieces), n, command_end, scope=category_name,
                         basis="mention", section=section)
            if category_name == "docker" and re.match(r"^FROM\s", value, re.I):
                self.add("software", value, n, scope="container_base")
            if category_name == "script" and re.match(r"""^if\s+__name__\s*==\s*['"]__main__['"]""", value):
                self.add("entrypoint", self.path, n, scope="script")
            if category_name == "config" and re.match(
                r"""^["']?(?:model\w*|architectures|batch_size|precision|dtype|num_gpus|device)["']?\s*[:=]""", value, re.I
            ):
                self.add("configuration", value, n, scope="config")
            for kind, pattern in PATTERNS.items():
                if pattern.search(value):
                    self.add(kind, value, n, scope=category_name, basis="mention", section=section)
