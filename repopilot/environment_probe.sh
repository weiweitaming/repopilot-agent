# RepoPilot environment snapshot. Run with /bin/sh in the intended working directory.
export LC_ALL=C
export CONDA_NO_PLUGINS=true

emit() {
    if [ -n "$2" ]; then
        printf '%s\t%s\n' "$1" "$2"
    fi
}

probe() {
    if command -v timeout >/dev/null 2>&1; then
        timeout 8 "$@"
    else
        "$@"
    fi
}

tool_version() {
    tool_key="$1"
    shift
    executable=
    for tool_name in "$@"; do
        if executable=$(command -v "$tool_name" 2>/dev/null); then break; fi
    done
    if [ -z "$executable" ]; then
        emit "software.$tool_key" "not_found"
        return
    fi
    # macOS developer-tool stubs can launch an installer on machines without CLT.
    case "$os:$executable" in
        Darwin:/usr/bin/git|Darwin:/usr/bin/cc|Darwin:/usr/bin/gcc|Darwin:/usr/bin/clang)
            xcode-select -p >/dev/null 2>&1 || return
            ;;
    esac
    if result=$(probe "$executable" --version 2>/dev/null); then
        emit "software.$tool_key" "$(printf '%s\n' "$result" | head -n 1)"
    fi
}

printf '%s\n' REPOPILOT_ENV_BEGIN_V1
os=$(uname -s 2>/dev/null)
emit os "$os"
emit observed_at "$(date -u +%Y-%m-%dT%H:%M:%SZ 2>/dev/null)"
emit architecture "$(uname -m 2>/dev/null)"
emit kernel "$(uname -r 2>/dev/null)"
emit logical_cpu_count "$(getconf _NPROCESSORS_ONLN 2>/dev/null)"
df -Pk . 2>/dev/null | awk 'NR == 2 {
    printf "disk_total_kib\t%s\ndisk_available_kib\t%s\n", $2, $4
}'

case "$os" in
    Linux)
        awk -F= '$1 == "PRETTY_NAME" {
            value = substr($0, index($0, "=") + 1)
            sub(/^"/, "", value); sub(/"$/, "", value)
            printf "os_version\t%s\n", value
            exit
        }' /etc/os-release 2>/dev/null
        awk -F: '/^model name[[:space:]]*:/ {
            sub(/^[[:space:]]+/, "", $2)
            printf "cpu_model\t%s\n", $2
            exit
        }' /proc/cpuinfo 2>/dev/null
        probe lscpu -p=SOCKET,CORE 2>/dev/null | awk '/^[0-9]+,[0-9]+$/ && !seen[$0]++ {cores++}
            END {if (cores) printf "physical_core_count\t%s\n", cores}'
        awk '$1 == "MemTotal:" {printf "memory_total_kib\t%s\n", $2}
             $1 == "MemAvailable:" {printf "memory_available_kib\t%s\n", $2}' /proc/meminfo 2>/dev/null

        if gpu=$(probe nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,driver_version --format=csv,noheader,nounits 2>/dev/null) && [ -n "$gpu" ]; then
            printf '%s\n' "$gpu" | awk 'NF {printf "gpu.nvidia\t%s\n", $0}'
        fi
        probe lspci -mm 2>/dev/null | awk -F'"' '
            $2 ~ /^(VGA compatible controller|3D controller|Display controller)$/ && $6 {
                printf "gpu.pci\t%s %s\n", $4, $6
            }'

        if toolkit=$(probe nvcc --version 2>/dev/null); then
            printf '%s\n' "$toolkit" | awk '/, release / {
                sub(/^.*release /, ""); sub(/,.*/, "")
                printf "software.cuda_toolkit\t%s\n", $0
            }'
        elif ! command -v nvcc >/dev/null 2>&1; then
            emit software.cuda_toolkit not_found
        fi
        ;;
    Darwin)
        emit os_version "$(sw_vers -productVersion 2>/dev/null)"
        cpu=$(sysctl -n machdep.cpu.brand_string 2>/dev/null)
        cores=$(sysctl -n hw.physicalcpu 2>/dev/null)
        memory=$(sysctl -n hw.memsize 2>/dev/null)
        emit cpu_model "$cpu"
        emit physical_core_count "$cores"
        emit memory_total_bytes "$memory"
        if [ -z "$cpu" ] || [ -z "$memory" ] || [ -z "$cores" ]; then
            probe system_profiler SPHardwareDataType -detailLevel mini 2>/dev/null |
                awk -v cpu="$cpu" -v memory="$memory" -v cores="$cores" '
                /^[[:space:]]+(Chip|Processor Name): / && !cpu {
                    sub(/^.*: /, ""); printf "cpu_model\t%s\n", $0
                }
                /^[[:space:]]+Memory: / && !memory {
                    sub(/^.*: /, ""); printf "memory_display\t%s\n", $0
                }
                /^[[:space:]]+Total Number of Cores: / && !cores {
                    sub(/^.*: /, ""); printf "physical_core_count\t%s\n", $1
                }'
        fi
        probe system_profiler SPDisplaysDataType -detailLevel mini 2>/dev/null | awk '
            function gpu() {
                if (name) printf "gpu.apple\t%s|%s|%s\n", name, cores, vram
            }
            /Chipset Model: / {gpu(); sub(/^.*: /, ""); name = $0; cores = ""; vram = ""}
            /Total Number of Cores: / {sub(/^.*: /, ""); cores = $0}
            /VRAM \(Total\): / {sub(/^.*: /, ""); vram = $0}
            END {gpu()}'
        ;;
esac

tool_version conda conda
tool_version git git
tool_version cmake cmake
tool_version compiler cc gcc clang
tool_version docker docker

python_executable=$1
if [ -z "$python_executable" ]; then
    python_executable=$(command -v python3 2>/dev/null || command -v python 2>/dev/null)
fi
if [ -n "$python_executable" ] && [ "$os:$python_executable" = "Darwin:/usr/bin/python3" ] && ! xcode-select -p >/dev/null 2>&1; then
    python_executable=
fi
if [ -n "$python_executable" ]; then
    if result=$(probe "$python_executable" --version 2>&1); then
        emit software.python "$(printf '%s\n' "$result" | head -n 1)"
    fi
    # Read distribution metadata without importing frameworks or executing .pth files.
    probe "$python_executable" -I -S - <<'REPOPILOT_PYTHON' 2>/dev/null
import re
import sys
import sysconfig
from importlib.metadata import distributions
from pathlib import Path

executable = Path(sys.executable)
prefix = executable.parent.parent
if (prefix / "pyvenv.cfg").is_file():
    paths = sysconfig.get_paths(vars={"base": str(prefix), "platbase": str(prefix)})
else:
    paths = sysconfig.get_paths()
libraries = sorted({paths["purelib"], paths["platlib"]})
packages = {
    "torch": "pytorch", "tensorflow": "tensorflow", "tensorflow-cpu": "tensorflow_cpu",
    "nvidia-cuda-runtime-cu11": "cuda_runtime_cu11",
    "nvidia-cuda-runtime-cu12": "cuda_runtime_cu12",
    "nvidia-cuda-runtime-cu13": "cuda_runtime_cu13",
}
detected = set()
for distribution in distributions(path=libraries):
    name = re.sub(r"[-_.]+", "-", (distribution.metadata.get("Name") or "").lower())
    if name in packages and name not in detected:
        version = distribution.version
        if version and re.fullmatch(r"[\w.+!-]+", version, re.ASCII):
            print("software.{}\t{}".format(packages[name], version))
            detected.add(name)
# Metadata may live in a user site, a .pth path or another Python environment.
REPOPILOT_PYTHON
else
    emit software.python not_found
fi

printf '%s\n' REPOPILOT_ENV_END_V1
