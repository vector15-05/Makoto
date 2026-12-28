"""Which actions the Lead may choose from (PRD section 6)."""

from dataclasses import dataclass
from enum import StrEnum

from makoto.verdict import MIN_SUCCESSFUL_SEEDS


class Action(StrEnum):
    ENGINEER = "engineer"
    FULL_RUN = "full_run"
    AUDITOR = "auditor"
    REPORT = "report"


@dataclass(frozen=True, kw_only=True)
class Progress:
    """Where a run stands. Results describe the current attempt only; None means not done yet."""

    max_attempts: int
    max_audit_revisions: int
    attempts_used: int = 0
    audit_revisions_used: int = 0
    gpu_budget_exhausted: bool = False
    has_code: bool = False
    smoke_passed: bool | None = None
    successful_seeds: int | None = None
    audit_passed: bool | None = None

    def __post_init__(self) -> None:
        # Each step needs the one before it. A gap means results leaked in from an older attempt.
        if self.smoke_passed is not None and not self.has_code:
            raise ValueError("a smoke test needs code")
        if self.successful_seeds is not None and not self.smoke_passed:
            raise ValueError("a full run needs a passed smoke test")
        if self.audit_passed is not None and not self.ready_for_audit:
            raise ValueError("an audit needs a full run with enough successful seeds")

    @property
    def ready_for_audit(self) -> bool:
        return self.successful_seeds is not None and self.successful_seeds >= MIN_SUCCESSFUL_SEEDS

    @property
    def attempts_remain(self) -> bool:
        return self.attempts_used < self.max_attempts

    @property
    def revisions_remain(self) -> bool:
        return self.audit_revisions_used < self.max_audit_revisions


def allowed_actions(progress: Progress) -> tuple[Action, ...]:
    """Allowed actions, best default first. Never empty."""
    p = progress
    retry = (Action.ENGINEER, Action.REPORT) if p.attempts_remain else (Action.REPORT,)

    if p.gpu_budget_exhausted:
        needs_audit = p.ready_for_audit and p.audit_passed is None
        return (Action.AUDITOR,) if needs_audit else (Action.REPORT,)
    if not p.has_code:
        # Without this check, an Engineer that never returns code would be called forever.
        return (Action.ENGINEER,) if p.attempts_remain else (Action.REPORT,)
    if p.smoke_passed is None:
        raise ValueError("new code must be smoke tested before the Lead decides")
    if not p.smoke_passed:
        return retry
    if p.successful_seeds is None:
        return (Action.FULL_RUN,)
    if not p.ready_for_audit:
        return retry
    if p.audit_passed is None:
        return (Action.AUDITOR,)
    if p.audit_passed:
        return (Action.REPORT,)
    return retry if p.revisions_remain else (Action.REPORT,)
