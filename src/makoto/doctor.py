"""Check that this machine can run experiments, and say how to fix what is missing."""

import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from makoto import sandbox
from makoto.config import load_config
from makoto.errors import MakotoError
from makoto.gpu import read_memory
from makoto.models import create_model
from makoto.sandbox import Mount, Sandbox

MIN_FREE_DISK_GB = 15

TOOLKIT_FIX = (
    "Install the NVIDIA Container Toolkit, then run: "
    "sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml "
    "(run it again after a driver update)"
)

# Uses the GPU the way an experiment does: same image, same restrictions.
_GPU_SCRIPT = """
import torch
x = torch.ones(256, 256, device="cuda")
assert (x @ x)[0, 0].item() == 256
print("PyTorch", torch.__version__, "works on", torch.cuda.get_device_name(0))
"""


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str
    fix: str = ""


def run_checks(root: Path) -> Iterator[Check]:
    """Each check in turn. Those that depend on a failed one are left out."""
    docker = _docker()
    yield docker
    yield _gpu()
    yield _memory()
    yield _disk(root)
    if docker.passed:
        image = _image()
        yield image
        if image.passed:
            yield _gpu_in_container()
    yield _models()


def _docker() -> Check:
    name = "Docker"
    if shutil.which("docker") is None:
        return Check(name, False, "not installed", "Install Docker, then start it.")
    try:
        result = subprocess.run(
            ["docker", "version", "--format", "{{.Server.Version}}"],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except subprocess.TimeoutExpired:
        return Check(name, False, "not answering", "Restart Docker.")
    if result.returncode == 0:
        return Check(name, True, f"version {result.stdout.strip()}")
    if "permission denied" in result.stderr.lower():
        fix = "Add yourself to the docker group, then log in again: sudo usermod -aG docker $USER"
        return Check(name, False, "you don't have permission to use it", fix)
    return Check(name, False, "not running", "Start it: sudo systemctl start docker")


def _gpu() -> Check:
    try:
        memory = read_memory()
    except MakotoError as error:
        return Check("GPU", False, str(error), "Check that nvidia-smi works on its own.")
    detail = (
        f"{memory.name}, {memory.free_gb:.1f} of {memory.total_gb:.1f} GB free. "
        f"Experiments may use {memory.budget_gb:.1f} GB."
    )
    return Check("GPU", True, detail)


def _memory() -> Check:
    try:
        limit = sandbox.memory_limit_mb() / 1024
    except MakotoError as error:
        return Check("System memory", False, str(error), "Close some programs.")
    return Check("System memory", True, f"experiments may use {limit:.1f} GB")


def _disk(root: Path) -> Check:
    folder = root if root.exists() else Path.cwd()
    free = shutil.disk_usage(folder).free / 1024**3
    fix = f"Free up space. At least {MIN_FREE_DISK_GB} GB is recommended."
    return Check("Disk", free >= MIN_FREE_DISK_GB, f"{free:.0f} GB free", fix)


def _image() -> Check:
    if sandbox.image_exists():
        return Check("Sandbox image", True, sandbox.image_tag())
    return Check("Sandbox image", False, "missing or out of date", "Run: makoto build-image")


def _models() -> Check:
    """Whether the settings are complete. This doesn't call a model, so it costs nothing."""
    try:
        config = load_config()
        for choice in config.models.values():
            create_model(choice)
    except MakotoError as error:
        return Check("Models", False, str(error), "See .env.example for the settings.")
    names = sorted({str(choice) for choice in config.models.values()})
    rate = config.requests_per_minute
    limit = f", at most {rate:g} requests per minute" if rate else ""
    return Check("Models", True, f"{', '.join(names)}{limit} (not contacted)")


def _gpu_in_container() -> Check:
    name = "GPU in the sandbox"
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "check.py").write_text(_GPU_SCRIPT)
        box = Sandbox(
            name=f"makoto-doctor-{Path(folder).name}",
            run_id="doctor",
            script="check.py",
            arguments=[],
            mounts=[Mount(Path(folder), "/work")],
            timeout_seconds=120,
            memory_mb=sandbox.MIN_MEMORY_MB,
            gpu=True,
        )
        try:
            finished = sandbox.run_sandbox(box)
        except MakotoError as error:
            if "CDI" in str(error) or "nvidia.com" in str(error):
                return Check(name, False, "Docker can't use the GPU", TOOLKIT_FIX)
            return Check(name, False, str(error))
    last_line = (finished.log.strip().splitlines() or ["no output"])[-1]
    if finished.exit_code == 0 and not finished.stopped:
        return Check(name, True, last_line)
    return Check(name, False, last_line, TOOLKIT_FIX)
