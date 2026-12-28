"""GPU memory, measured from outside the experiment (PRD section 3).

All sizes are in GiB, which is what "4 GB" of VRAM means. Only the first GPU is used.
"""

import fcntl
import os
import subprocess
import tempfile
import threading
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from makoto.errors import MakotoError

BUDGET_SHARE = 0.85
_SMI = ("nvidia-smi", "--id=0", "--format=csv,noheader,nounits")


class GpuError(MakotoError):
    pass


@dataclass(frozen=True)
class GpuMemory:
    name: str
    total_gb: float
    used_gb: float
    free_gb: float

    @property
    def budget_gb(self) -> float:
        """What an experiment may use. The rest is headroom for the desktop and the driver."""
        return round(self.free_gb * BUDGET_SHARE, 2)


def read_memory() -> GpuMemory:
    command = [*_SMI, "--query-gpu=name,memory.total,memory.used,memory.free"]
    try:
        output = subprocess.run(
            command, capture_output=True, text=True, timeout=30, check=True
        ).stdout
        name, *sizes = output.strip().rsplit(", ", 3)
        total, used, free = (int(size) / 1024 for size in sizes)
    except FileNotFoundError:
        raise GpuError("nvidia-smi was not found. Install the NVIDIA driver.") from None
    except (subprocess.SubprocessError, ValueError) as error:
        raise GpuError(f"The GPU can't be read with nvidia-smi: {error}") from error
    return GpuMemory(name=name, total_gb=total, used_gb=used, free_gb=free)


class PeakMemory:
    """Tracks the highest GPU memory use above what was in use at the start.

    A crashed experiment can't report its own peak, and a dishonest one could lie about it.
    Peaks shorter than the sampling interval can be missed.
    """

    INTERVAL_MS = 200

    def __init__(self, baseline_gb: float) -> None:
        self.baseline_gb = baseline_gb
        self.peak_gb = 0.0
        self.recent_gb: deque[float] = deque(maxlen=300)  # the last minute, everything in use

    def __enter__(self) -> Self:
        # One process that keeps printing: starting nvidia-smi can take over a second.
        self._process = subprocess.Popen(
            [*_SMI, "--query-gpu=memory.used", f"--loop-ms={self.INTERVAL_MS}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            start_new_session=True,
        )
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._process.kill()
        self._process.wait()
        self._thread.join(timeout=5)

    def _read(self) -> None:
        for line in self._process.stdout:
            if line.strip().isdecimal():
                used = int(line) / 1024
                self.recent_gb.append(used)
                self.peak_gb = max(self.peak_gb, used - self.baseline_gb)


@contextmanager
def only_gpu_job(notify: Callable[[str], None]) -> Iterator[None]:
    """Wait for this user's other GPU jobs to finish, in any run folder, then hold the GPU."""
    folder = Path(os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir())
    with (folder / f"makoto-gpu-{os.getuid()}.lock").open("w") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            notify("Waiting for another run to finish with the GPU")
            fcntl.flock(file, fcntl.LOCK_EX)
        yield
