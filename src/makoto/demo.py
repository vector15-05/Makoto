"""A scripted reproduction of a made-up paper, with no API key, GPU or Docker.

The agents' answers are fixed, but the workflow is the real one and the numbers are measured.
"""

import subprocess
import sys
import time
from importlib.resources import files
from pathlib import Path

from makoto.agents import (
    Agents,
    AuditRequest,
    EngineerBriefing,
    LeadBriefing,
    LeadDecision,
    ReaderRequest,
)
from makoto.policy import Action
from makoto.runner import Job, PrepareResult, failed_result, measured_result
from makoto.schemas import (
    AuditReport,
    ExperimentCode,
    HiddenSpec,
    PaperSpec,
    PublicSpec,
    RunMode,
    RunResult,
    RunStatus,
)

PAPER = "demo paper (made up)"


def _shipped(name: str) -> str:
    return (files("makoto") / "demo_files" / name).read_text(encoding="utf-8")


PAPER_TEXT = _shipped("paper.txt")
PREPARE = _shipped("prepare.py")
EXPERIMENT = _shipped("experiment.py")
# The first attempt forgets that CSV cells are text, so it crashes in the smoke test.
BROKEN_EXPERIMENT = EXPERIMENT.replace("[float(cell) for cell in row]", "row")


def demo_agents() -> Agents:
    return Agents(reader=_reader, engineer=_engineer, auditor=_auditor, lead=_lead)


def _reader(request: ReaderRequest) -> PaperSpec:
    return PaperSpec(
        public=PublicSpec.model_validate(
            {
                "title": "A Tiny Linear Classifier for Two Overlapping Clouds",
                "claim": "Logistic regression separates two overlapping Gaussian clouds.",
                "task": "binary classification",
                "dataset": "two synthetic Gaussian clouds",
                "method": "logistic regression trained by stochastic gradient descent",
                "metric_name": "test_accuracy",
                "metric_unit": "percent",
                "higher_is_better": True,
                "hyperparameters": [
                    {"name": "learning_rate", "value": "0.05", "source": "stated"},
                    {"name": "epochs", "value": "3", "source": "stated"},
                    {"name": "batch_size", "value": "1", "source": "assumed"},
                ],
                "evaluation_protocol": {
                    "split": "2000 held-out test points",
                    "preprocessing": "none",
                    "selection_rule": "weights after the last epoch",
                },
                "missing_details": [
                    {
                        "detail": "initial weights",
                        "assumption": "small random values that depend on the seed",
                    }
                ],
                "estimated_vram_gb": 0,
                "estimated_gpu_minutes": 0,
                "feasible": True,
                "feasibility_reason": "It trains on a CPU in under a second.",
            }
        ),
        hidden=HiddenSpec(target_value=93.1, tolerance=1.0, source_quote_location="Table 1"),
    )


def _engineer(briefing: EngineerBriefing) -> ExperimentCode:
    first = briefing.attempt == 1
    return ExperimentCode(
        prepare_script=PREPARE,
        experiment_script=BROKEN_EXPERIMENT if first else EXPERIMENT,
        notes="First version." if first else "Convert the CSV cells to numbers before training.",
    )


def _lead(briefing: LeadBriefing) -> LeadDecision:
    return LeadDecision(action=Action.ENGINEER, guidance="Fix the error shown in the log.")


def _auditor(request: AuditRequest) -> AuditReport:
    return AuditReport.model_validate(
        {
            "passed": True,
            "issues": [
                {
                    "severity": "minor",
                    "description": "The data is the same for every seed, so the spread between "
                    "seeds leaves out variation in the data.",
                    "evidence": "prepare.py uses random.Random(0)",
                }
            ],
            "faithful_to_paper": True,
            "leakage_found": False,
            "hardcoding_found": False,
        }
    )


class DemoRunner:
    """Runs the demo scripts directly on this machine, and refuses to run anything else.

    This is the one exception to the sandbox rule, because the code ships with Makoto.
    """

    def vram_budget_gb(self) -> None:
        return None

    def prepare(self, work: Path, data: Path, timeout_seconds: float) -> PrepareResult:
        status, _, log = _execute(work / "prepare.py", ["--data", data], timeout_seconds)
        return PrepareResult(status, log)

    def run(self, job: Job) -> RunResult:
        arguments = ["--data", job.data, "--out", job.out, "--seed", job.seed]
        if job.mode is RunMode.SMOKE:
            arguments.append("--smoke")
        status, seconds, log = _execute(job.work / "experiment.py", arguments, job.timeout_seconds)
        (job.out / "log.txt").write_text(log, encoding="utf-8")
        if status is RunStatus.OK:
            return measured_result(job, seconds, log)
        return failed_result(job, status, seconds, log)

    def rerun_commands(self, job: Job, run_folder: Path) -> list[str]:
        work, data = job.work.relative_to(run_folder), job.data.relative_to(run_folder)
        return [
            "mkdir -p rerun",
            f"python {work}/prepare.py --data {data}",
            f"python {work}/experiment.py --data {data} --out rerun --seed 0",
        ]


def _execute(
    script: Path, arguments: list[object], timeout_seconds: float
) -> tuple[RunStatus, float, str]:
    if script.read_text(encoding="utf-8") not in (PREPARE, EXPERIMENT, BROKEN_EXPERIMENT):
        raise PermissionError(f"{script} is not one of the demo's own scripts")
    # Absolute paths, because the script runs from its own folder. -I ignores the user's setup.
    paths = [str(a.resolve() if isinstance(a, Path) else a) for a in arguments]
    command = [sys.executable, "-I", str(script.resolve()), *paths]
    start = time.monotonic()
    try:
        process = subprocess.run(
            command,
            cwd=script.parent,
            env={},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as error:
        log = (error.stdout or b"").decode(errors="replace")
        return RunStatus.TIMEOUT, time.monotonic() - start, log
    status = RunStatus.OK if process.returncode == 0 else RunStatus.ERROR
    return status, time.monotonic() - start, process.stdout.decode(errors="replace")
