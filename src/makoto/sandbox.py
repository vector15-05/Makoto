"""Run generated code in a locked-down Docker container (PRD section 9).

Docker reduces the risk of running untrusted code. It is not a perfect boundary.
"""

import hashlib
import json
import os
import shlex
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from makoto.errors import MakotoError
from makoto.schemas import RunStatus

IMAGE_FOLDER = Path(__file__).with_name("image")
GPU_DEVICE = "nvidia.com/gpu=0"
PREPARE_NETWORK = "makoto-prepare"

MAX_PROCESSES = 512
MAX_MEMORY_MB = 8192
MIN_MEMORY_MB = 2048
MAX_FOLDER_GB = 10  # for each of /data and /out
SHARED_MEMORY = "1g"  # PyTorch's data loaders need more than Docker's 64 MB
TEMPORARY_SPACE = "1g"

# The container also stops itself, in case Makoto is killed and can't. Makoto's own limit is
# reached first, so this only matters then.
SELF_STOP_GRACE_SECONDS = 60


class SandboxError(MakotoError):
    """The sandbox itself is not working. Never blamed on the experiment."""


@dataclass(frozen=True)
class Mount:
    source: Path
    target: str
    writable: bool = False


@dataclass(frozen=True, kw_only=True)
class Sandbox:
    """One container, running one script from /work."""

    name: str
    run_id: str
    script: str
    arguments: Sequence[str]
    mounts: Sequence[Mount]
    timeout_seconds: float
    memory_mb: int
    gpu: bool = False
    network: str = "none"


@dataclass(frozen=True)
class Stop:
    """Why a container was stopped before it finished."""

    status: RunStatus
    message: str


@dataclass(frozen=True, kw_only=True)
class Finished:
    exit_code: int
    stopped: Stop | None
    out_of_system_memory: bool
    seconds: float
    log: str


def image_tag() -> str:
    """Named after its contents, so an image built from older files is never used by mistake."""
    contents = [(IMAGE_FOLDER / name).read_bytes() for name in ("Dockerfile", "requirements.txt")]
    return f"makoto-sandbox:{hashlib.sha256(b''.join(contents)).hexdigest()[:12]}"


def docker_command(box: Sandbox, *, detach: bool = True) -> list[str]:
    """The full `docker run` command. Every restriction in PRD section 9 is set here."""
    if os.getuid() == 0:
        raise SandboxError("Don't run Makoto as root: the code it runs must not be root either.")
    self_stop = int(box.timeout_seconds) + SELF_STOP_GRACE_SECONDS
    memory = f"{box.memory_mb}m"
    command = [
        "docker", "run", "--detach" if detach else "--rm",
        "--name", box.name,
        "--label", f"makoto.run={box.run_id}",
        "--pull", "never",
        "--init",
        # Who the code runs as
        "--user", f"{os.getuid()}:{os.getgid()}",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        # What it can reach
        "--network", box.network,
        "--read-only",
        "--tmpfs", f"/tmp:rw,nosuid,nodev,size={TEMPORARY_SPACE}",
        # How much it can use
        "--memory", memory,
        "--memory-swap", memory,  # the same value means no swap
        "--shm-size", SHARED_MEMORY,
        "--cpus", str(max(1, (os.cpu_count() or 1) - 2)),
        "--pids-limit", str(MAX_PROCESSES),
        "--ulimit", f"fsize={int(MAX_FOLDER_GB * 1024**3)}",
        "--log-driver", "json-file",
        "--log-opt", "max-size=2m",
        "--log-opt", "max-file=2",
    ]  # fmt: skip
    if box.gpu:
        command += ["--label", f"makoto.gpu={os.getuid()}", "--device", GPU_DEVICE]
    for mount in box.mounts:
        source = str(mount.source)
        if any(character in source for character in ',"\n'):
            # These would be read as extra mount options.
            raise SandboxError(f"Docker can't use a folder with this name: {source}")
        option = f"type=bind,src={source},dst={mount.target}"
        command += ["--mount", option if mount.writable else f"{option},readonly"]
    return [
        *command, image_tag(),
        "timeout", "--kill-after=10", str(self_stop),
        "python", "-u", f"/work/{box.script}", *box.arguments,
    ]  # fmt: skip


def rerun_command(box: Sandbox, run_folder: Path) -> str:
    """The same container as a shell command, to be typed in the run's folder."""
    here = f"src={run_folder.resolve()}/"
    return " ".join(
        f'"{part.replace(here, "src=$PWD/")}"' if here in part else shlex.quote(part)
        for part in docker_command(box, detach=False)
    )


def run_sandbox(box: Sandbox, watch: Callable[[], Stop | None] = lambda: None) -> Finished:
    """Run a container to its end. It is always removed, also on Ctrl+C.

    `watch` is called about twice a second and may stop the container early.
    """
    start = time.monotonic()
    folders = [mount.source for mount in box.mounts if mount.writable]
    next_size_check = start
    stopped = None
    try:
        started = _docker(*docker_command(box)[1:])
        if started.returncode != 0:
            raise SandboxError(f"Docker couldn't start the container.\n{started.stderr.strip()}")
        waiting = subprocess.Popen(
            ["docker", "wait", box.name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            while stopped is None:
                try:
                    waiting.wait(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    now = time.monotonic()
                stopped = watch()
                if stopped is None and now - start >= box.timeout_seconds:
                    limit = f"{box.timeout_seconds:.0f} seconds"
                    stopped = Stop(RunStatus.TIMEOUT, f"Stopped after the limit of {limit}.")
                if stopped is None and now >= next_size_check:
                    stopped = _check_sizes(folders)
                    next_size_check = time.monotonic() + 5
        finally:
            waiting.kill()
            waiting.wait()
        seconds = time.monotonic() - start
        if stopped:
            _docker("kill", box.name)
        state = _state(box.name)
        logs = _docker("logs", box.name, merge_output=True).stdout
    finally:
        _docker("rm", "--force", "--volumes", box.name)
    return Finished(
        exit_code=state["ExitCode"],
        stopped=stopped or _check_sizes(folders),
        out_of_system_memory=state["OOMKilled"],
        seconds=seconds,
        log=logs,
    )


def remove_containers(label: str) -> None:
    """Remove containers left by a Makoto that was killed. Only ever matches Makoto's labels."""
    found = _docker("ps", "--all", "--quiet", "--filter", f"label=makoto.{label}")
    if found.returncode != 0:
        raise SandboxError(f"Docker isn't working.\n{found.stderr.strip()}")
    if names := found.stdout.split():
        _docker("rm", "--force", "--volumes", *names)


def ensure_prepare_network() -> None:
    """A network of its own, so prepare.py can't talk to containers on Docker's default one."""
    if _docker("network", "inspect", PREPARE_NETWORK).returncode == 0:
        return
    option = "com.docker.network.bridge.enable_icc=false"
    created = _docker("network", "create", "--opt", option, PREPARE_NETWORK)
    if created.returncode != 0 and "already exists" not in created.stderr:
        raise SandboxError(f"Docker couldn't create a network.\n{created.stderr.strip()}")


def main_packages() -> list[str]:
    """The packages an experiment may use, with their versions."""
    wanted = (IMAGE_FOLDER / "requirements.in").read_text().splitlines()
    pinned = (IMAGE_FOLDER / "requirements.txt").read_text().splitlines()
    names = {line for line in wanted if line and not line.startswith("#")}
    return [line.split()[0] for line in pinned if line.partition("==")[0] in names]


def image_exists() -> bool:
    return _docker("image", "inspect", image_tag()).returncode == 0


def require_image() -> None:
    if not image_exists():
        raise SandboxError("The sandbox image is missing or out of date. Run: makoto build-image")


def build_image() -> bool:
    """Build the image, showing Docker's own progress. Returns whether it worked."""
    try:
        command = ["docker", "build", "--tag", image_tag(), str(IMAGE_FOLDER)]
        return subprocess.run(command).returncode == 0
    except FileNotFoundError:
        raise SandboxError("Docker is not installed.") from None


def memory_limit_mb() -> int:
    """System memory for an experiment: what is free now, less some room for everything else."""
    lines = Path("/proc/meminfo").read_text().splitlines()
    available = next(int(line.split()[1]) // 1024 for line in lines if "MemAvailable" in line)
    limit = min(MAX_MEMORY_MB, available - 1024)
    if limit < MIN_MEMORY_MB:
        raise SandboxError(
            f"Only {available / 1024:.1f} GB of system memory is available. "
            f"At least {(MIN_MEMORY_MB + 1024) / 1024:.0f} GB is needed. Close some programs."
        )
    return limit


def folder_gb(folder: Path) -> float:
    """Space used on disk. Links are not followed, because the contents are untrusted."""
    blocks = 0
    for parent, _, files in os.walk(folder):
        for name in files:
            try:
                blocks += os.lstat(os.path.join(parent, name)).st_blocks
            except OSError:
                continue  # deleted since it was listed
    return blocks * 512 / 1024**3


def _check_sizes(folders: Sequence[Path]) -> Stop | None:
    if any(folder_gb(folder) > MAX_FOLDER_GB for folder in folders):
        return Stop(RunStatus.ERROR, f"Stopped for writing more than {MAX_FOLDER_GB} GB.")
    return None


def _state(name: str) -> dict:
    result = _docker("inspect", "--format", "{{json .State}}", name)
    if result.returncode != 0:
        raise SandboxError("The container disappeared while it was running. Was Docker restarted?")
    return json.loads(result.stdout)


def _docker(*arguments: str, merge_output: bool = False) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["docker", *arguments],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT if merge_output else subprocess.PIPE,
            text=True,
            errors="replace",
            timeout=120,
            # Ctrl+C is for Makoto, which still needs Docker to clean up.
            start_new_session=True,
        )
    except FileNotFoundError:
        raise SandboxError("Docker is not installed.") from None
    except subprocess.TimeoutExpired:
        raise SandboxError(f"Docker did not answer: docker {arguments[0]}") from None
