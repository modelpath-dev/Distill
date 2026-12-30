"""Hardware detection, used by init to pick an engine and filter models."""

import platform
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Machine:
    chip: str
    mem_gb: float
    disk_gb: float
    engine: str | None  # None means we can't train here

    def label(self) -> str:
        return f"{self.chip} · {self.mem_gb:.0f} GB memory · {self.disk_gb:.0f} GB free disk"


def _sysctl(key: str) -> str:
    return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=True).stdout.strip()


def _linux_mem() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split()[1]) / 1024**2
    return 0.0


def _nvidia() -> tuple[str, float] | None:
    """Name and memory (GB) of the first NVIDIA GPU, or None."""
    try:
        q = ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]
        first = subprocess.run(q, capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
        name, sep, mib = first.rpartition(",")
        name = name.strip()
        if not sep or not name:
            return None
        return name, int(mib) / 1024
    except (OSError, subprocess.CalledProcessError, IndexError, ValueError):
        return None


def detect(where: Path | None = None) -> Machine:
    sysname, arch = platform.system(), platform.machine()
    disk = shutil.disk_usage(where or Path.home()).free / 1024**3

    if sysname == "Darwin":
        chip = _sysctl("machdep.cpu.brand_string")
        mem = int(_sysctl("hw.memsize")) / 1024**3
        engine = "mlx" if arch == "arm64" else None
    elif sysname == "Linux":
        gpu = _nvidia()  # training runs on the GPU, so its memory is what has to fit
        chip, mem = gpu or (platform.processor() or arch, _linux_mem())
        engine = "cuda" if gpu else None
    else:
        chip, mem, engine = arch, 0.0, None

    return Machine(chip=chip, mem_gb=mem, disk_gb=disk, engine=engine)
