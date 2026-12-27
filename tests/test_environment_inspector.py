import json
from pathlib import Path
import platform
import subprocess
import sys

import pytest

from repopilot.environment_inspector import (
    BEGIN, END, inspect_local, load_environments, parse_environment, probe_command, save_environment,
)
from repopilot.environment_models import EnvironmentProfile


def frame(*rows):
    return "\n".join([BEGIN, *rows, END, ""])


LINUX = frame(
    "os\tLinux",
    "os_version\tUbuntu 24.04.1 LTS",
    "architecture\tx86_64",
    "kernel\t6.8.0",
    "observed_at\t2026-12-04T08:00:00Z",
    "cpu_model\tAMD EPYC",
    "physical_core_count\t16",
    "logical_cpu_count\t32",
    "memory_total_kib\t67108864",
    "memory_available_kib\t50331648",
    "disk_total_kib\t100000",
    "disk_available_kib\t80000",
    'gpu.nvidia\t"NVIDIA A100, PCIe", 40960, 2048, 38912, 23, 550.90.07',
    "gpu.nvidia\tNVIDIA A100, 40960, N/A, N/A, N/A, 550.90.07",
    "gpu.pci\tNVIDIA Corporation A100",
    "gpu.pci\tAMD Radeon",
    "software.cuda_toolkit\t12.4",
    "software.cuda_runtime_cu12\t12.4.127",
    "software.python\tPython 3.12.7",
    "software.pytorch\t2.5.0+cu124",
    "software.docker\tnot_found",
)


def test_parse_linux_nvidia_uses_units_and_reports_unknowns():
    profile = parse_environment("prompt before frame\n" + LINUX + "shell prompt\n", "lab", "web_terminal")
    assert profile.os == "Linux"
    assert profile.device_type == "web_terminal"
    assert profile.logical_cpu_count == 32
    assert profile.physical_core_count == 16
    assert profile.observed_at.isoformat() == "2026-12-04T08:00:00+00:00"
    assert profile.memory_total_bytes == 64 * 1024**3
    assert profile.memory_available_bytes == 48 * 1024**3
    assert profile.disk_available_bytes == 80000 * 1024
    assert profile.gpu_count == 3
    assert profile.gpus[0].name == "NVIDIA A100, PCIe"
    assert profile.gpus[0].memory_free_bytes == 38912 * 1024**2
    assert profile.gpus[0].utilization_pct == 23
    assert profile.gpus[0].driver_version == "550.90.07"
    assert profile.gpus[1].memory_used_bytes is None
    assert profile.gpus[-1].source == "lspci"
    assert profile.software["cuda_toolkit"].version == "12.4"
    assert profile.software["cuda_runtime_cu12"].version == "12.4.127"
    assert profile.software["pytorch"].version == "2.5.0+cu124"
    assert profile.software["docker"].status == "not_found"
    assert profile.software["cmake"].status == "unknown"
    assert "gpus.1.memory_used_bytes" in profile.unknown_fields


def test_apple_unified_memory_stays_separate():
    profile = parse_environment(frame(
        "os\tDarwin", "architecture\tarm64", "memory_display\t16 GB",
        "gpu.apple\tApple M5|8|", "software.compiler\tApple clang version 21.0.0 (build)",
    ), "mac", "local")
    assert profile.memory_total_bytes == 16 * 1024**3
    assert profile.gpus[0].memory_type == "unified"
    assert profile.gpus[0].cores == 8
    assert profile.gpus[0].memory_total_bytes is None
    assert profile.software["compiler"].reported_version.startswith("Apple clang ")
    assert "gpus.0.memory_total_bytes" in profile.unknown_fields


def test_incomplete_fields_are_unknown_and_unexpected_keys_are_dropped():
    profile = parse_environment(frame(
        "os\tLinux", "architecture\tx86_64", "architecture\tarm64",
        "gpu.nvidia\tbroken", "software.python\terror", "unrelated\tignore this",
    ), "lab", "ssh")
    assert profile.os == "Linux"
    assert profile.architecture is None
    assert profile.gpu_count is None
    assert profile.gpu_status == "unknown"
    assert profile.software["python"].status == "unknown"
    assert "gpu_count" in profile.unknown_fields
    assert "ignore this" not in profile.model_dump_json()


@pytest.mark.parametrize("text", ["", BEGIN, LINUX + LINUX])
def test_invalid_probe_frames_are_rejected(text):
    with pytest.raises(ValueError, match="one complete"):
        parse_environment(text, "lab", "ssh")


def test_save_multiple_devices_and_update_one(tmp_path):
    local = parse_environment(frame("os\tDarwin"), "mac", "local")
    lab = parse_environment(LINUX, "lab", "ssh")
    lab_file = save_environment(lab, tmp_path)
    save_environment(local, tmp_path)
    newer = parse_environment(frame("os\tLinux", "logical_cpu_count\t48"), "lab", "ssh")
    assert save_environment(newer, tmp_path) == lab_file
    assert load_environments(tmp_path) == [newer, local]
    assert EnvironmentProfile.model_validate_json(lab_file.read_bytes()) == newer
    with pytest.raises(ValueError):
        parse_environment(LINUX, "../outside", "ssh")


def test_probe_command_runs_in_mock_linux_shell(tmp_path, monkeypatch):
    uname = tmp_path / "uname"
    uname.write_text("#!/bin/sh\ncase \"$1\" in -s) echo Linux;; -m) echo x86_64;; -r) echo 6.8.0;; esac\n")
    nvidia = tmp_path / "nvidia-smi"
    nvidia.write_text("#!/bin/sh\ncase \"$1\" in --query-gpu=*) echo 'NVIDIA T4, 15360, 0, 15360, 0, 535.42.00';; *) exit 1;; esac\n")
    for tool in [uname, nvidia]:
        tool.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + ":/usr/bin:/bin")
    result = subprocess.run(
        ["/bin/sh"], input=probe_command(), text=True, capture_output=True, cwd=tmp_path,
        timeout=15, check=True,
    )
    profile = parse_environment(result.stdout, "mock-linux", "ssh")
    assert profile.os == "Linux"
    assert profile.gpus[0].memory_total_bytes == 15360 * 1024**2
    assert profile.disk_available_bytes is not None


@pytest.mark.skipif(platform.system() not in {"Darwin", "Linux"}, reason="supported local probe hosts")
def test_actual_local_probe(tmp_path):
    profile = inspect_local(workdir=tmp_path)
    assert profile.os == platform.system()
    assert profile.architecture
    assert profile.software["python"].version == platform.python_version()
    assert profile.disk_total_bytes > 0


def test_remote_cli_saves_and_lists_pasted_report(tmp_path):
    cwd = Path(__file__).resolve().parents[1]
    module = [sys.executable, "-m", "repopilot.environment_inspector"]
    saved = tmp_path / "profiles"
    imported = subprocess.run(
        [*module, "import", "-", "--device-id", "lab", "--device-type", "web_terminal",
         "--save-dir", str(saved)], input=LINUX, text=True, capture_output=True, cwd=cwd, check=True,
    )
    listed = subprocess.run([*module, "list", str(saved)], text=True, capture_output=True, cwd=cwd, check=True)
    assert json.loads(listed.stdout) == [json.loads(imported.stdout)]


def test_probe_isolated_from_target_and_pythonpath(tmp_path, monkeypatch):
    marker = tmp_path / "executed"
    for module in ("torch", "sitecustomize", "fixture_shadow"):
        (tmp_path / f"{module}.py").write_text(f'open({str(marker)!r}, "w").close()\n')
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path) + ":.")
    profile = inspect_local(workdir=tmp_path, modules=("fixture_shadow", "json"))
    assert not marker.exists()
    assert profile.disk_target == str(tmp_path.resolve())
    assert profile.modules == {"fixture_shadow": False, "json": True}
    assert profile.evidence["cuda"] == "torch.cuda.is_available()"
    assert profile.evidence["mps"] == "torch.backends.mps.is_available()"
    assert "static_verdict" not in profile.model_dump_json()


def test_remote_device_json_import_preserves_negative_and_unknown(tmp_path):
    sample = EnvironmentProfile(device_id="local", device_type="local", cuda=False, mps=None,
                                evidence={"cuda": "torch.cuda.is_available()"})
    result = subprocess.run(
        [sys.executable, "-m", "repopilot.environment_inspector", "import", "-", "--device-id", "lab",
         "--save-dir", str(tmp_path)], input=sample.model_dump_json(), text=True, capture_output=True,
        cwd=Path(__file__).resolve().parents[1], check=True)
    profile = EnvironmentProfile.model_validate_json(result.stdout)
    assert load_environments(tmp_path) == [profile]
    assert profile.device_id == "lab" and profile.device_type == "remote"
    assert profile.cuda is False and profile.mps is None and profile.evidence == sample.evidence
    assert "mps" in profile.unknown_fields and "cuda" not in profile.unknown_fields
