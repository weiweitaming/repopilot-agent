import subprocess

import pytest

from repopilot import github
from repopilot.models import RepositoryProfile
from repopilot.repo_analyzer import analyze_repository


URL = "https://github.com/example/model"


def local_git(directory, *args):
    return subprocess.check_output(["git", "-C", str(directory), *args], text=True).strip()


@pytest.fixture
def repository(tmp_path, monkeypatch):
    source = tmp_path / "repository"
    source.mkdir()
    local_git(source, "init", "-q", "--initial-branch=main")
    local_git(source, "config", "user.email", "test@example.com")
    local_git(source, "config", "user.name", "RepoPilot test")
    local_git(source, "config", "commit.gpgsign", "false")
    local_git(source, "config", "core.hooksPath", "/dev/null")
    files = {
        "README.md": "# Demo\n\nTraining used 8 A100 GPUs.\nDownload pretrained weights.\n"
                     "Get the test dataset.\n```sh\npython scripts/infer.py --cpu\n```\n",
        "pyproject.toml": '[build-system]\nrequires = ["setuptools"]\n'
                          '[project]\nrequires-python = ">=3.11"\ndependencies = [\n'
                          ' "torch>=2.2",\n "numpy; python_version < \'3.14\'",\n]\n'
                          '[project.optional-dependencies]\ndev = ["pytest"]\n'
                          '[project.scripts]\npredict = "demo:predict"\n',
        "requirements.txt": "numpy==2.1 # local pin\n-r other.txt\n",
        "environment.yml": "dependencies:\n  - python=3.12\n  - pip:\n    - tensorboard==2.12.0\n",
        "scripts/infer.py": 'raise RuntimeError("this script must never run")\n'
                            'if __name__ == "__main__":\n    pass\n',
        "setup.py": 'raise RuntimeError("this script must never run")\n'
                    'setup(python_requires=">=3.10", install_requires=["click"])\n',
        "Dockerfile": "FROM nvidia/cuda:12.3.2-base-ubuntu22.04\n",
        "configs/model config.json": '{\n  "batch_size": 4\n}\n',
    }
    for name, data in files.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data, encoding="utf-8")
    (source / "README-alias.md").symlink_to("README.md")
    (source / "requirements-binary.txt").write_bytes(b"\0data")
    (source / "requirements-large.txt").write_bytes(b"x" * (256 * 1024 + 1))
    local_git(source, "add", ".")
    local_git(source, "commit", "-qm", "initial")
    commit = local_git(source, "rev-parse", "HEAD")

    original_git = github.git

    def redirect_fetch(directory, *args):
        if args[0] == "fetch":
            subprocess.run(
                ["git", "-c", "protocol.file.allow=always", "fetch", "--quiet",
                 "--depth=1", str(source), args[-1]],
                cwd=directory, check=True, capture_output=True,
            )
            return b""
        return original_git(directory, *args)

    monkeypatch.setattr(github, "git", redirect_fetch)
    return source, commit


def test_profile_and_evidence(repository):
    source, commit = repository
    report = analyze_repository(URL + ".git/", "main")
    assert report.repository_url == URL
    assert report.commit == commit
    assert report.requested_ref == "main"
    assert RepositoryProfile.model_validate_json(report.model_dump_json()) == report
    findings = {(f.kind, f.value, f.scope) for f in report.findings}
    assert ("python", ">=3.11", "runtime") in findings
    assert ("dependency", "torch>=2.2", "runtime") in findings
    assert ("dependency", "setuptools", "build") in findings
    assert ("dependency", "pytest", "optional:dev") in findings
    assert ("dependency", "numpy==2.1", "requirements_file") in findings
    assert ("dependency", "python=3.12", "conda") in findings
    assert ("dependency", "tensorboard==2.12.0", "conda:pip") in findings
    assert ("dependency", "click", "runtime") in findings
    assert ("entrypoint", "predict = demo:predict", "console_script") in findings
    assert ("entrypoint", "scripts/infer.py", "script") in findings
    assert ("command", "python scripts/infer.py --cpu", "readme") in findings
    assert ("software", "FROM nvidia/cuda:12.3.2-base-ubuntu22.04", "container_base") in findings
    assert ("weights", "Download pretrained weights.", "readme") in findings
    assert ("dataset", "Get the test dataset.", "readme") in findings
    hardware = next(f for f in report.findings if f.kind == "hardware")
    assert hardware.value == "Training used 8 A100 GPUs."
    assert hardware.basis == "mention"
    assert hardware.verification == "static_only"
    assert {f.path for f in report.files_read}.isdisjoint(report.skipped)
    assert "README-alias.md" not in {f.path for f in report.files_read}
    assert report.skipped["requirements-binary.txt"] == "binary file"
    assert report.skipped["requirements-large.txt"] == "file size limit"
    assert any("left unresolved" in warning for warning in report.warnings)

    for f in report.findings:
        evidence = f.evidence
        lines = (source / evidence.path).read_text().split("\n")
        assert evidence.text == "\n".join(lines[evidence.line_start-1:evidence.line_end])
        assert evidence.commit == commit
        assert evidence.url.startswith(f"{URL}/blob/{commit}/")
    config = next(f for f in report.findings if f.kind == "configuration")
    assert config.evidence.url.endswith("/configs/model%20config.json#L2")


def test_branch_movement_cannot_change_pinned_commit(repository):
    source, commit = repository
    (source / "README.md").write_text("Inference requires a GPU.\n", encoding="utf-8")
    local_git(source, "commit", "-qam", "update")
    current_commit = local_git(source, "rev-parse", "HEAD")
    assert analyze_repository(URL).commit == current_commit
    pinned = analyze_repository(URL, commit)
    assert pinned.commit == commit
    assert any("8 A100" in f.value for f in pinned.findings)


@pytest.mark.parametrize("url", [
    "http://github.com/example/model",
    "https://token@github.com/example/model",
    "https://github.com.evil.test/example/model",
    "https://github.com/example/model/tree/main",
])
def test_only_github_repo_urls(url):
    with pytest.raises(github.RepositoryError, match="Expected https"):
        analyze_repository(url)


@pytest.mark.parametrize("ref", ["--help", "", "refs/*", "main:other"])
def test_invalid_ref_is_rejected_before_fetch(ref):
    with pytest.raises(github.RepositoryError):
        analyze_repository(URL, ref)
