"""How experiment code is run."""

import os
import re
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from makoto import sandbox
from makoto.gpu import PeakMemory, only_gpu_job, read_memory
from makoto.metrics import MetricsError, load_metrics
from makoto.sandbox import Finished, Mount, Sandbox, SandboxError, Stop
from makoto.schemas import MetricUnit, RunMode, RunResult, RunStatus

LOG_TAIL_CHARACTERS = 4000
_GPU_MEMORY_ERROR = re.compile(r"CUDA out of memory|torch\.(cuda\.)?OutOfMemoryError")


@dataclass(frozen=True, kw_only=True)
class Job:
    """One run of experiment.py for one seed."""

    attempt: int
    seed: int
    mode: RunMode
    work: Path
    data: Path
    out: Path
    timeout_seconds: float
    vram_budget_gb: float | None
    metric_name: str
    metric_unit: MetricUnit


@dataclass(frozen=True)
class PrepareResult:
    status: RunStatus
    log: str = ""


class Runner(Protocol):
    def vram_budget_gb(self) -> float | None:
        """GPU memory an experiment may use, or None if it doesn't use a GPU."""

    def prepare(self, work: Path, data: Path, timeout_seconds: float) -> PrepareResult:
        """Run prepare.py, which fills the empty folder `data`."""

    def run(self, job: Job) -> RunResult:
        """Run experiment.py, which writes to the empty folder `job.out`."""

    def rerun_commands(self, job: Job, run_folder: Path) -> list[str]:
        """Shell commands that repeat `job` by hand, typed in the run's folder."""


class DockerRunner:
    """Runs generated code in the sandbox."""

    def __init__(self, run_id: str, notify: Callable[[str], None] = lambda message: None) -> None:
        self.run_id = run_id
        self.notify = notify

    def vram_budget_gb(self) -> float:
        sandbox.require_image()  # asked for first, so a missing image is found out early
        return read_memory().budget_gb

    def prepare(self, work: Path, data: Path, timeout_seconds: float) -> PrepareResult:
        sandbox.require_image()
        # The run is locked, so any container that still has its label is left over from a kill.
        sandbox.remove_containers(f"run={self.run_id}")
        sandbox.ensure_prepare_network()
        finished = sandbox.run_sandbox(
            Sandbox(
                name=f"makoto-{self.run_id}-prepare",
                run_id=self.run_id,
                script="prepare.py",
                arguments=["--data", "/data"],
                mounts=[Mount(work.resolve(), "/work"), Mount(data.resolve(), "/data", True)],
                timeout_seconds=timeout_seconds,
                memory_mb=sandbox.memory_limit_mb(),
                network=sandbox.PREPARE_NETWORK,
            )
        )
        status, log = _explain(finished)
        return PrepareResult(status, log[-LOG_TAIL_CHARACTERS:])

    def run(self, job: Job) -> RunResult:
        sandbox.require_image()
        budget = job.vram_budget_gb
        if budget is None:
            raise ValueError("a sandboxed run needs a VRAM budget")
        with only_gpu_job(self.notify):
            # Makoto holds the GPU now, so any of its GPU containers are left over from a kill.
            sandbox.remove_containers(f"gpu={os.getuid()}")
            before = _wait_for_memory(budget)
            box = self._experiment(job, sandbox.memory_limit_mb())
            with PeakMemory(before) as memory:
                finished = sandbox.run_sandbox(box, lambda: _over_budget(memory.peak_gb, budget))
        status, log = _explain(finished, memory.peak_gb, budget)
        # A run can go over budget and finish between two checks.
        if status is RunStatus.OK and (stop := _over_budget(memory.peak_gb, budget)):
            status, log = stop.status, f"{log.rstrip()}\n{stop.message}"
        _write_log(job.out / "log.txt", log)
        if status is RunStatus.OK:
            return measured_result(job, finished.seconds, log, memory.peak_gb)
        return failed_result(job, status, finished.seconds, log, memory.peak_gb)

    def rerun_commands(self, job: Job, run_folder: Path) -> list[str]:
        box = self._experiment(job, sandbox.MAX_MEMORY_MB)
        return ["mkdir -p rerun", sandbox.rerun_command(box, run_folder)]

    def _experiment(self, job: Job, memory_mb: int) -> Sandbox:
        smoke = ["--smoke"] if job.mode is RunMode.SMOKE else []
        return Sandbox(
            name=f"makoto-{self.run_id}-{job.attempt}-{job.mode}-{job.seed}",
            run_id=self.run_id,
            script="experiment.py",
            arguments=["--data", "/data", "--out", "/out", "--seed", str(job.seed), *smoke],
            mounts=[
                Mount(job.work.resolve(), "/work"),
                Mount(job.data.resolve(), "/data"),
                Mount(job.out.resolve(), "/out", True),
            ],
            timeout_seconds=job.timeout_seconds,
            memory_mb=memory_mb,
            gpu=True,
        )


def _explain(
    finished: Finished, peak_gb: float | None = None, budget_gb: float | None = None
) -> tuple[RunStatus, str]:
    """Why a container ended, with the reason added to its log for the Engineer."""
    if finished.stopped:
        status, reason = finished.stopped.status, finished.stopped.message
    elif finished.out_of_system_memory:
        status = RunStatus.OUT_OF_MEMORY
        reason = "Ran out of system memory (RAM), not GPU memory."
    elif finished.exit_code == 0:
        return RunStatus.OK, finished.log
    elif budget_gb is not None and _GPU_MEMORY_ERROR.search(finished.log):
        status = RunStatus.OUT_OF_MEMORY
        reason = f"Ran out of GPU memory. Peak: {peak_gb:.2f} GB. Limit: {budget_gb:.2f} GB."
    else:
        status, reason = RunStatus.ERROR, f"Exited with code {finished.exit_code}."
    return status, f"{finished.log.rstrip()}\n{reason}"


def _over_budget(peak_gb: float, budget_gb: float) -> Stop | None:
    if peak_gb <= budget_gb:
        return None
    message = f"Used too much GPU memory. Peak: {peak_gb:.2f} GB. Limit: {budget_gb:.2f} GB."
    return Stop(RunStatus.OUT_OF_MEMORY, message)


def _wait_for_memory(budget_gb: float) -> float:
    """Check that the budget is still free, and return what is already in use.

    If another program has taken the memory, that must not count against the experiment.
    """
    for wait in (1, 2, 3, 0):  # memory from the previous run can take a moment to be released
        memory = read_memory()
        if memory.free_gb >= budget_gb:
            return memory.used_gb
        time.sleep(wait)
    raise SandboxError(
        f"This run needs {budget_gb:.2f} GB of GPU memory, but only {memory.free_gb:.2f} GB is "
        "free. Close whatever else is using the GPU, then resume the run."
    )


def _write_log(path: Path, log: str) -> None:
    """Write into a folder the experiment controlled, without following a link it left there."""
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)
    with path.open("x", encoding="utf-8") as file:
        file.write(log)


def measured_result(
    job: Job, duration_seconds: float, log: str, peak_vram_gb: float = 0
) -> RunResult:
    """The result of a run that exited normally: valid only if its metrics are.

    `peak_vram_gb` is what Makoto measured. The experiment's own figure is used if it is higher.
    """
    try:
        metrics = load_metrics(
            job.out / "metrics.json", metric_name=job.metric_name, metric_unit=job.metric_unit
        )
    except MetricsError as error:
        log = f"{log.rstrip()}\n{error}"
        return failed_result(job, RunStatus.INVALID_METRICS, duration_seconds, log, peak_vram_gb)
    return RunResult(
        attempt=job.attempt,
        seed=job.seed,
        mode=job.mode,
        status=RunStatus.OK,
        metric_value=metrics.metric_value,
        metric_unit=metrics.metric_unit,
        peak_vram_gb=max(metrics.peak_vram_gb, peak_vram_gb),
        duration_seconds=duration_seconds,
        log_tail=log[-LOG_TAIL_CHARACTERS:],
    )


def failed_result(
    job: Job,
    status: RunStatus,
    duration_seconds: float,
    log: str,
    peak_vram_gb: float | None = None,
) -> RunResult:
    return RunResult(
        attempt=job.attempt,
        seed=job.seed,
        mode=job.mode,
        status=status,
        peak_vram_gb=peak_vram_gb,
        duration_seconds=duration_seconds,
        log_tail=log[-LOG_TAIL_CHARACTERS:],
    )
