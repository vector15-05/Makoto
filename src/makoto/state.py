"""What a run remembers between steps.

LangGraph saves this after every step, so it holds plain JSON data only. The contracts are
rebuilt from it when a step starts.
"""

from collections.abc import Sequence
from typing import Any, TypedDict

from pydantic import Field

from makoto.policy import Progress
from makoto.report import Attempt
from makoto.schemas import Model, RunMode, RunStatus
from makoto.verdict import MIN_SUCCESSFUL_SEEDS


class Settings(Model):
    """The limits chosen by the user when the run was started."""

    seeds: int = Field(default=3, ge=MIN_SUCCESSFUL_SEEDS)
    max_gpu_minutes: float = Field(default=120, gt=0)
    run_timeout_minutes: float = Field(default=45, gt=0)
    max_attempts: int = Field(default=4, ge=1)
    max_audit_revisions: int = Field(default=2, ge=0)

    @property
    def seed_list(self) -> list[int]:
        return list(range(self.seeds))

    @property
    def minutes_per_seed(self) -> float:
        """The longest a full run may take if every seed is to fit in the GPU budget."""
        return min(self.run_timeout_minutes, self.max_gpu_minutes / self.seeds)


class RunState(TypedDict, total=False):
    run_id: str
    vram_budget_gb: float | None  # measured once, so it stays the same for the whole run
    spec: dict[str, Any]  # PaperSpec, including the target
    decision: str  # the user's last answer at approval
    feedback: str  # for the Reader only
    code: dict[str, Any]  # ExperimentCode of the current attempt
    attempts: list[dict[str, Any]]  # list of Attempt; the last one is current
    action: str  # the Lead's last choice
    guidance: str  # from the Lead, already scrubbed


def gpu_seconds(attempts: Sequence[Attempt]) -> float:
    return sum(result.duration_seconds for a in attempts for result in a.results)


def progress_of(attempts: Sequence[Attempt], settings: Settings) -> Progress:
    """Summarise a run for the policy. Only the last attempt's results count.

    A new attempt starts with no results, so nothing from an older one can carry over.
    """
    current = attempts[-1] if attempts else None
    results = current.results if current else []
    smoke = [result for result in results if result.mode is RunMode.SMOKE]
    full = [result for result in results if result.mode is RunMode.FULL]
    failed_audits = [a for a in attempts[:-1] if a.audit and not a.audit.passed]
    return Progress(
        max_attempts=settings.max_attempts,
        max_audit_revisions=settings.max_audit_revisions,
        attempts_used=len(attempts),
        audit_revisions_used=len(failed_audits),
        gpu_budget_exhausted=gpu_seconds(attempts) >= settings.max_gpu_minutes * 60,
        has_code=current is not None,
        smoke_passed=smoke[-1].status is RunStatus.OK if smoke else None,
        successful_seeds=sum(r.status is RunStatus.OK for r in full) if full else None,
        audit_passed=current.audit.passed if current and current.audit else None,
    )
