"""Public V0.1 entry point for RepoPilot's static analysis."""
import argparse
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from os import replace

from .extract import Extractor, category
from .training_evidence import directory_example, module_proof, template_target, template_proof
from .github import RepositoryError, canonical_url, fetch_commit, list_files, read_blob
from .models import RepositoryProfile, StartupFact
from .startup import trace_startup
from .stage_analyzer import direct_python, find_stages, parse_command


MAX_FILES = 100
MAX_FILE_BYTES = 256 * 1024


def analyze_repository(url: str, ref: str | None = None, *, goal=None, chooser=None, single_process=False, focus=None) -> RepositoryProfile:
    repository_url = canonical_url(url)
    requested_ref = ref if ref is not None else "HEAD"
    with TemporaryDirectory(prefix="repopilot-") as temporary_directory:
        directory = Path(temporary_directory)
        commit = fetch_commit(directory, repository_url, requested_ref)
        profile = RepositoryProfile(repository_url=repository_url,
                                    requested_ref=requested_ref, commit=commit)
        return scan_snapshot(profile, list_files(directory, commit), lambda source: read_blob(directory, source),
                             goal=goal, chooser=chooser, single_process=single_process, focus=focus)


def scan_snapshot(profile, files, reader, *, goal=None, chooser=None, single_process=False, focus=None):
    """Analyze an immutable file inventory. Reuse the same limits for local imports."""
    sources = {source.path: source for source in files}
    contents = {}
    links = {}
    templates = {}

    def trace(stage):
        bindings = links.setdefault(stage.stage_id, {}) if chooser is not None else None
        return trace_startup(profile, stage, sources, read, links=bindings)

    def read(path):
        if path in contents:
            return contents[path]
        if path not in sources or path in profile.skipped:
            return None
        source = sources[path]
        if source.size > MAX_FILE_BYTES:
            profile.skipped[path] = "file size limit"
        elif len(profile.files_read) >= MAX_FILES:
            profile.skipped[path] = "file count limit"
        else:
            try:
                contents[path] = reader(source).replace("\r\n", "\n")
            except RepositoryError:
                raise
            except ValueError as error:
                profile.skipped[path] = str(error)
            else:
                profile.files_read.append(source)
        return contents.get(path)

    include_subtasks = goal == "training" and isinstance(focus, dict) and focus.get("subtasks")
    candidates = [(path, category(path, include_subtasks=include_subtasks))
                  for path in sorted(sources, key=lambda p: (p.count("/"), p))]
    # Give existing entry points and their imported modules first use of the file budget.
    for generic in (False, True):
        batch = [(path, kind) for path, kind in candidates if kind and (kind == "generic_script") == generic]
        if not batch:
            continue
        for path, kind in batch:
            content = read(path)
            if content is not None:
                Extractor(profile, path, content).scan(kind)
        if not generic:
            direct = {}
            template_docs = []
            docs = {}
            for item in profile.findings:
                if item.kind != "command" or item.scope != "readme":
                    continue
                doc = item.evidence
                directory = PurePosixPath(doc.path).parent
                parsed = parse_command(item.value)
                if not parsed:
                    target = template_target(item.value)
                    if target:
                        matches = {target, (directory / target).as_posix()}.intersection(sources)
                        if len(matches) == 1:
                            template_docs.append((matches.pop(), item, None))
                    continue
                if not parsed[0].endswith(".py"):
                    continue
                root = parsed[0]
                local = (directory / root).as_posix()
                key = f"command:{doc.path}:{doc.line_start}"
                if not directory.parts and doc.line_start > 1 and root not in sources:
                    if doc.path not in docs:
                        docs[doc.path] = Extractor(profile, doc.path, read(doc.path))
                    previous = docs[doc.path].evidence(doc.line_start - 1)
                    relative = directory_example(previous.text, item.value)
                    if relative and relative in sources:
                        template_docs.append((relative, item, previous))
                if direct_python(item.value):
                    matches = {root, local}.intersection(sources)
                    if len(matches) != 1:
                        profile.command_paths[key] = None
                        profile.warnings.append(f"{key}: ambiguous or missing direct script {local} or {root}")
                        continue
                    path, = matches
                    profile.command_paths[key] = path
                    direct.setdefault(path, doc)
                elif not directory.parts:
                    continue
                elif root in sources and local in sources:
                    profile.command_paths[key] = None
                    profile.warnings.append(f"{key}: ambiguous script paths {local} and {root}")
                elif root in sources:
                    profile.command_paths[key] = root
            for path, item, previous in template_docs:
                content = read(path)
                if not content:
                    continue
                proof = module_proof(content) if previous else template_proof(content)
                if not proof:
                    continue
                doc = item.evidence
                key = f"template:{doc.path}:{doc.line_start}"
                ex = Extractor(profile, path, content)
                evidence = [ex.evidence(node.lineno) for node in proof]
                if previous:
                    evidence.insert(0, previous)
                    profile.command_paths[f"command:{doc.path}:{doc.line_start}"] = None
                templates[key] = StartupFact(kind="unresolved",
                    value="training directory" if previous else "training template",
                    evidence=doc, trace=evidence)
                profile.findings.append(item.model_copy(update={
                    "kind": "entrypoint", "scope": "training_template", "value": path}))
            if direct:
                from .direct_script import inspect_direct
                for path, doc in direct.items():
                    content = read(path)
                    if content is not None:
                        inspect_direct(profile, path, content, doc)
        stages, _ = find_stages(profile)
        for stage in stages:
            if stage.entrypoint.endswith(".py") and stage.stage_id not in profile.startup:
                profile.startup[stage.stage_id] = trace(stage)
                if stage.stage_id in templates:
                    profile.startup[stage.stage_id].append(templates[stage.stage_id])
    if chooser is not None and goal in {"training", "inference", "evaluation"}:
        from .entry_agent import discover
        variants = discover(profile, goal, sources, read, chooser, single_process=single_process, focus=focus)
        if goal == "training" and single_process and isinstance(focus, dict) and not variants:
            from .training_focus import retain_templates
            retain_templates(profile, sources, read, focus.get("text"))
        for stage in find_stages(profile)[0]:
            if stage.discovery == "model_candidate":
                if variants and stage.entrypoint == variants[0].entrypoint:
                    groups = [profile.startup.get(s.stage_id, []) for s in variants]
                    shared = [f for f in groups[0] if f.kind in {"module", "backend", "automatic_route"}
                              and all(f in group for group in groups[1:])]
                    if goal == "inference":
                        from .checkpoint_paths import shared_checkpoint
                        checkpoint = shared_checkpoint(profile, variants, read)
                        if checkpoint:
                            shared.append(checkpoint)
                    shared.append(StartupFact(kind="unresolved", value=goal + " variant",
                                              evidence=stage.evidence, trace=[s.evidence for s in variants[:8]]))
                    profile.startup[stage.stage_id] = shared
                else:
                    profile.startup[stage.stage_id] = trace(stage)
        from .evidence_agent import supplement
        supplement(profile, [s for s in find_stages(profile)[0] if s.kind == goal], read, chooser, links, sources)
    if goal in (None, "training"):
        from .training_focus import titles_for
        profile.training_titles = dict(titles_for(find_stages(profile)[0], contents))
    if include_subtasks and len(include_subtasks) == 1:
        from .training_review import verify_candidate
        verify_candidate(profile, set(include_subtasks), sources, read)
    if not profile.files_read:
        profile.warnings.append("No supported text files analyzed")
    return profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Statically analyze a public GitHub repository")
    parser.add_argument("url", help="https://github.com/OWNER/REPO")
    parser.add_argument("--ollama-model", help="Optional local model for missing Python entries")
    parser.add_argument("--single-process", action="store_true", help="Review direct Python entry candidates")
    parser.add_argument("--goal", choices=("inference", "training", "evaluation"), default="inference")
    parser.add_argument("--ref", help="branch, tag or commit (default: remote HEAD)")
    parser.add_argument("-o", "--output", type=Path, help="write JSON to this file")
    args = parser.parse_args()
    try:
        from .entry_agent import local_model
        chooser = local_model(args.ollama_model) if args.ollama_model else None
        report = analyze_repository(args.url, args.ref, goal=args.goal, chooser=chooser, single_process=args.single_process)
        payload = report.model_dump_json(indent=2) + "\n"
        if args.output is None:
            print(payload, end="")
        else:
            with TemporaryDirectory(prefix=".repopilot-", dir=args.output.parent) as directory:
                staged = Path(directory) / args.output.name
                staged.write_text(payload, encoding="utf-8")
                replace(staged, args.output)
    except (ValueError, OSError) as error:
        parser.exit(1, f"RepoPilot: {error}\n")


if __name__ == "__main__":
    main()
