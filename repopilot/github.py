"""Read immutable Git objects from a shallow, bare public GitHub snapshot."""
import os
import re
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

from .models import SourceFile


class RepositoryError(ValueError):
    pass


def canonical_url(value: str) -> str:
    parts = urlsplit(value)
    path = parts.path.removesuffix("/").removesuffix(".git")
    if (parts.scheme != "https" or parts.netloc.lower() != "github.com"
            or parts.query or parts.fragment
            or not re.fullmatch(r"/[A-Za-z0-9-]+/[A-Za-z0-9_.-]+", path)
            or path.split("/")[-1] in {".", ".."}):
        raise RepositoryError("Expected https://github.com/OWNER/REPO")
    return "https://github.com" + path


def git(directory: Path, *args: str) -> bytes:
    # Ignore local URL rewrites, credential helpers, replacement objects and hooks.
    env = {k: os.environ[k] for k in ("PATH", "TMPDIR", "HTTPS_PROXY", "https_proxy",
                                       "NO_PROXY", "no_proxy") if k in os.environ}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
               GIT_TERMINAL_PROMPT="0", GIT_ALLOW_PROTOCOL="https", LC_ALL="C")
    try:
        result = subprocess.run(
            ["git", "-c", "core.hooksPath=/dev/null", "-c", "http.followRedirects=false",
             *args], cwd=directory, env=env, stdin=subprocess.DEVNULL,
            capture_output=True, timeout=90,
        )
    except FileNotFoundError as error:
        raise RepositoryError("Git executable unavailable") from error
    except subprocess.TimeoutExpired as error:
        raise RepositoryError(f"Git {args[0]} timed out") from error
    if result.returncode:
        raise RepositoryError(f"Git {args[0]} failed (exit {result.returncode}). "
                              "Check the repository URL, ref and network access.")
    return result.stdout


def fetch_commit(directory: Path, url: str, ref: str) -> str:
    if not ref or ref.startswith("-") or ref == "@" or ref != ref.strip():
        raise RepositoryError("Invalid Git ref")
    git(directory, "check-ref-format", "--allow-onelevel", ref)
    git(directory, "init", "--bare", "--quiet", "--template=")
    git(directory, "fetch", "--quiet", "--depth=1", "--no-tags",
        "--no-recurse-submodules", url + ".git", ref)
    return git(directory, "rev-parse", "--verify", "FETCH_HEAD^{commit}").decode().strip()


def list_files(directory: Path, commit: str) -> list[SourceFile]:
    files = []
    for record in git(directory, "ls-tree", "-rlz", commit).split(b"\0"):
        if not record:
            continue
        metadata, path = record.split(b"\t", 1)
        mode, _, blob, size = metadata.split()
        if mode in {b"100644", b"100755"}:
            files.append(SourceFile(path=os.fsdecode(path), blob=blob.decode(), size=int(size)))
    return files


def read_blob(directory: Path, source: SourceFile) -> str:
    data = git(directory, "cat-file", "blob", source.blob)
    if b"\0" in data:
        raise ValueError("binary file")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("non-UTF-8 file") from error
