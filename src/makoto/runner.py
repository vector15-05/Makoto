"""How experiment code is run. Phase 3 adds the Docker sandbox behind this interface."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from makoto.metrics import MetricsError, load_metrics
from makoto.schemas import MetricUnit, RunMode, RunResult, RunStatus

LOG_TAIL_CHARACTERS = 4000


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
    metric_name: str
    metric_unit: MetricUnit


@dataclass(frozen=True)
class PrepareResult:
    status: RunStatus
    log: str = ""


class Runner(Protocol):
    def prepare(self, work: Path, data: Path, timeout_seconds: float) -> PrepareResult:
        """Run prepare.py, which fills the empty folder `data`."""

    def run(self, job: Job) -> RunResult:
        """Run experiment.py, which writes to the empty folder `job.out`."""

    def rerun_commands(self, work: str, data: str) -> list[str]:
        """Shell commands that repeat the final run by hand, from the run's folder."""


def measured_result(job: Job, duration_seconds: float, log: str) -> RunResult:
    """The result of a run that exited normally: valid only if its metrics are."""
    try:
        metrics = load_metrics(
            job.out / "metrics.json", metric_name=job.metric_name, metric_unit=job.metric_unit
        )
    except MetricsError as error:
        log = f"{log.rstrip()}\n{error}"
        return failed_result(job, RunStatus.INVALID_METRICS, duration_seconds, log)
    return RunResult(
        attempt=job.attempt,
        seed=job.seed,
        mode=job.mode,
        status=RunStatus.OK,
        metric_value=metrics.metric_value,
        metric_unit=metrics.metric_unit,
        peak_vram_gb=metrics.peak_vram_gb,
        duration_seconds=duration_seconds,
        log_tail=log[-LOG_TAIL_CHARACTERS:],
    )


def failed_result(job: Job, status: RunStatus, duration_seconds: float, log: str) -> RunResult:
    return RunResult(
        attempt=job.attempt,
        seed=job.seed,
        mode=job.mode,
        status=status,
        duration_seconds=duration_seconds,
        log_tail=log[-LOG_TAIL_CHARACTERS:],
    )
