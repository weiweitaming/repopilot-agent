"""Capture, import and store read-only snapshots of environments."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime
import json
import os
import shutil
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from .environment_models import DeviceType, EnvironmentProfile, GPUProfile, SoftwareVersion


PROBE = Path(__file__).with_name("environment_probe.sh")
BEGIN = "REPOPILOT_ENV_BEGIN_V1"
END = "REPOPILOT_ENV_END_V1"
MAX_PROBE_BYTES = 256 * 1024
SOFTWARE = (
    "python", "conda", "pytorch", "tensorflow", "tensorflow_cpu", "git", "cmake", "compiler",
    "docker", "cuda_toolkit", "cuda_runtime_cu11", "cuda_runtime_cu12", "cuda_runtime_cu13",
)
VERSION = re.compile(r"(?<!\d)\d+(?:\.\d+)+(?:[a-zA-Z]+\d+)?(?:[+-][\w.]+)?")
NUMBER = re.compile(r"\d{1,16}", re.ASCII)
UNITS = {"B": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3}


def probe_command() -> str:
    return "/bin/sh <<'REPOPILOT_SHELL'\n" + PROBE.read_text(encoding="utf-8") + "REPOPILOT_SHELL\n"


def integer(value: str | None, multiplier: int = 1) -> int | None:
    if value and NUMBER.fullmatch(value):
        return int(value) * multiplier
    return None


def display_bytes(value: str | None) -> int | None:
    match = re.fullmatch(r"(\d{1,10}) (B|KB|MB|GB)", value or "")
    return int(match[1]) * UNITS[match[2]] if match else None


def decode_probe(text: str) -> dict[str, list[str]]:
    if len(text.encode("utf-8")) > MAX_PROBE_BYTES:
        raise ValueError("Probe output exceeds the size limit")
    lines = text.splitlines()
    if lines.count(BEGIN) != 1 or lines.count(END) != 1 or lines.index(END) <= lines.index(BEGIN):
        raise ValueError("Expected one complete RepoPilot probe output between the BEGIN and END markers")

    fields = defaultdict(list)
    for line in lines[lines.index(BEGIN) + 1:lines.index(END)]:
        key, separator, value = line.partition("\t")
        value = value.strip()
        if separator and value and len(value) <= 1024 and value.isprintable():
            fields[key].append(value)
    return fields


def parse_gpus(fields: dict[str, list[str]]) -> list[GPUProfile]:
    gpus = []
    for line in fields.get("gpu.nvidia", []):
        row = next(csv.reader([line], skipinitialspace=True, strict=False))
        if len(row) != 6 or not row[0].strip():
            continue
        name, total, used, free, activity, driver = (value.strip() for value in row)
        utilization = integer(activity)
        gpus.append(GPUProfile(
            name=name, source="nvidia-smi",
            memory_total_bytes=integer(total, 1024**2), memory_used_bytes=integer(used, 1024**2),
            memory_free_bytes=integer(free, 1024**2),
            utilization_pct=utilization if utilization is not None and utilization <= 100 else None,
            driver_version=driver if VERSION.fullmatch(driver) else None,
        ))
    found_nvidia = bool(gpus)
    for name in fields.get("gpu.pci", []):
        if not found_nvidia or not name.lower().startswith("nvidia "):
            gpus.append(GPUProfile(name=name, source="lspci"))
    for line in fields.get("gpu.apple", []):
        parts = line.split("|")
        if len(parts) == 3 and parts[0]:
            name, cores, vram = parts
            total = display_bytes(vram)
            memory_type = "unknown"
            if total is not None:
                memory_type = "dedicated"
            elif re.match(r"^Apple M\d", name):
                memory_type = "unified"
            gpus.append(GPUProfile(name=name, source="system_profiler", cores=integer(cores),
                                   memory_type=memory_type, memory_total_bytes=total))
    return gpus


def software_version(value: str | None) -> SoftwareVersion:
    if value == "not_found":
        return SoftwareVersion(status="not_found")
    match = VERSION.search(value or "")
    if match:
        return SoftwareVersion(status="detected", version=match.group(), reported_version=value)
    return SoftwareVersion()


def parse_environment(text: str, device_id: str, device_type: DeviceType) -> EnvironmentProfile:
    if text.lstrip().startswith("{"):
        if len(text.encode("utf-8")) > MAX_PROBE_BYTES:
            raise ValueError("Probe output exceeds the size limit")
        payload = json.loads(text)
        payload.update(device_id=device_id, device_type=device_type)
        return EnvironmentProfile.model_validate(payload)
    fields = decode_probe(text)

    def single(key: str) -> str | None:
        values = set(fields.get(key, []))
        return next(iter(values)) if len(values) == 1 else None

    timestamp = single("observed_at")
    observed_at = None
    if timestamp:
        try:
            observed_at = datetime.strptime(timestamp, "%Y-%m-%dT%H:%M:%S%z")
        except ValueError:
            pass
    total_memory = integer(single("memory_total_bytes")) or integer(single("memory_total_kib"), 1024)
    if total_memory is None:
        total_memory = display_bytes(single("memory_display"))
    gpus = parse_gpus(fields)
    return EnvironmentProfile(
        device_id=device_id, device_type=device_type, observed_at=observed_at,
        os=single("os"), os_version=single("os_version"), kernel=single("kernel"),
        architecture=single("architecture"), cpu_model=single("cpu_model"),
        physical_core_count=integer(single("physical_core_count")),
        logical_cpu_count=integer(single("logical_cpu_count")),
        memory_total_bytes=total_memory, memory_available_bytes=integer(single("memory_available_kib"), 1024),
        disk_total_bytes=integer(single("disk_total_kib"), 1024),
        disk_available_bytes=integer(single("disk_available_kib"), 1024),
        gpus=gpus, gpu_status="detected" if gpus else "unknown",
        software={name: software_version(single(f"software.{name}")) for name in SOFTWARE},
    )


def inspect_local(device_id: str = "local", workdir: Path | None = None, *,
                  modules: tuple[str, ...] = ()) -> EnvironmentProfile:
    if any(not name.isidentifier() for name in modules):
        raise ValueError("Expected top-level Python module names")
    target = (workdir or Path.cwd()).resolve(strict=True)
    if not target.is_dir():
        raise ValueError("Expected a disk target directory")
    # Launch trusted tools outside the target. Never inherit PYTHONPATH, shell
    # startup files, relative PATH entries or dynamic library overrides.
    env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin:/usr/local/cuda/bin"}
    for name in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"):
        if name in os.environ:
            env[name] = os.environ[name]
    try:
        process = subprocess.run(
            ["/bin/sh", str(PROBE), sys.executable],
            cwd="/", env=env, stdin=subprocess.DEVNULL, capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=45, check=True,
        )
    except subprocess.TimeoutExpired as error:
        raise ValueError("Local environment probe timed out") from error
    except subprocess.CalledProcessError as error:
        raise ValueError(f"Local environment probe exited with status {error.returncode}") from error
    profile = parse_environment(process.stdout, device_id, "local")
    disk = shutil.disk_usage(target)
    profile.disk_target = str(target)
    profile.disk_total_bytes, profile.disk_available_bytes = disk.total, disk.free
    profile.evidence = {
        "system": "uname -smr, sw_vers or /etc/os-release",
        "cpu": "getconf, sysctl/system_profiler or /proc/cpuinfo and lscpu",
        "memory": "sysctl/system_profiler or /proc/meminfo",
        "disk": "shutil.disk_usage(disk_target)",
        "python": sys.executable + " -I -S -B",
        "pytorch": "find_spec('torch'), import torch, torch.__version__",
        "cuda": "torch.cuda.is_available()", "mps": "torch.backends.mps.is_available()",
    }
    try:
        runtime = subprocess.run(
            [sys.executable, "-I", "-S", "-B", str(PROBE.with_name("runtime_probe.py")), *modules],
            cwd="/", env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=30, check=True,
        )
        data = json.loads(runtime.stdout.splitlines()[-1])
        profile.modules = data["modules"]
        if modules:
            profile.evidence["modules"] = "importlib.util.find_spec (isolated top-level lookup only)"
        profile.evidence["libraries"] = os.pathsep.join(data["libraries"])
        profile.evidence.update({f"error.{k}": v for k, v in data["errors"].items()})
        profile.software["python"] = software_version(data["python"])
        profile.pytorch, profile.cuda, profile.mps = data["pytorch"], data["cuda"], data["mps"]
        if profile.pytorch is False:
            profile.software["pytorch"] = SoftwareVersion(status="not_found")
        elif data.get("version"):
            profile.software["pytorch"] = software_version(data["version"])
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError) as error:
        profile.evidence["error.runtime"] = type(error).__name__
    return profile


def save_environment(profile: EnvironmentProfile, directory: Path) -> Path:
    if Path(profile.device_id).name != profile.device_id:
        raise ValueError("Device ID must be a filename component")
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{profile.device_id}.json"
    with TemporaryDirectory(prefix=".repopilot-", dir=directory) as temporary:
        staged = Path(temporary) / target.name
        staged.write_text(profile.model_dump_json(indent=2) + "\n", encoding="utf-8")
        staged.replace(target)
    return target


def load_environments(directory: Path) -> list[EnvironmentProfile]:
    if not directory.is_dir():
        raise ValueError("Expected an environment profile directory")
    profiles = []
    for path in sorted(directory.glob("*.json")):
        if path.is_symlink() or not path.is_file():
            continue
        profile = EnvironmentProfile.model_validate_json(path.read_bytes())
        if path.stem != profile.device_id:
            raise ValueError(f"Profile filename does not match its device ID: {path.name}")
        profiles.append(profile)
    return profiles


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect existing device environments")
    commands = parser.add_subparsers(dest="command", required=True)
    local = commands.add_parser("local", help="Probe this macOS or Linux device")
    local.add_argument("--device-id", default="local")
    local.add_argument("--workdir", type=Path, help="Probe disk space for this working directory")
    local.add_argument("--module", action="append", default=[], help="Look up a top-level module without importing it")
    local.add_argument("--save-dir", type=Path)
    commands.add_parser("probe", help="Print a shell probe for a remote Linux terminal")
    remote = commands.add_parser("import", help="Import a device JSON or saved terminal output")
    remote.add_argument("output", help="Probe output file, or - to read from stdin")
    remote.add_argument("--device-id", required=True)
    remote.add_argument("--device-type", choices=("remote", "ssh", "web_terminal"), default="remote")
    remote.add_argument("--save-dir", type=Path)
    listing = commands.add_parser("list", help="Read the device profiles saved in a directory")
    listing.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "probe":
            print(probe_command(), end="")
            return
        if args.command == "list":
            profiles = load_environments(args.directory)
            print(json.dumps([profile.model_dump(mode="json") for profile in profiles],
                             indent=2, ensure_ascii=False))
            return
        if args.command == "local":
            profile = inspect_local(args.device_id, args.workdir, modules=tuple(args.module))
        else:
            if args.output == "-":
                content = sys.stdin.buffer.read(MAX_PROBE_BYTES + 1)
            else:
                with Path(args.output).open("rb") as stream:
                    content = stream.read(MAX_PROBE_BYTES + 1)
            profile = parse_environment(content.decode("utf-8"), args.device_id, args.device_type)
        if args.save_dir is not None:
            save_environment(profile, args.save_dir)
        print(profile.model_dump_json(indent=2))
    except (ValueError, OSError) as error:
        parser.exit(1, f"RepoPilot: {error}\n")


if __name__ == "__main__":
    main()
