"""The only way information reaches the Engineer and Lead (PRD section 8).

Everything here is built from redacted parts. Two things are passed on unchanged: hyperparameters,
which the user is warned about at approval, and the Engineer's own scripts, which it wrote without
knowing the target.
"""

import secrets
from collections.abc import Sequence

from makoto.agents import EngineerBriefing, LeadBriefing, RunFailure
from makoto.policy import Action
from makoto.redact import redact_audit, redact_spec, scrub
from makoto.report import Attempt
from makoto.schemas import AuditReport, ExperimentCode, PaperSpec, RunStatus


def untrusted(title: str, text: str) -> str:
    """Mark text as data. The random tag can't be closed by the text itself."""
    tag = f"untrusted-{secrets.token_hex(4)}"
    return f"## {title}\n<{tag}>\n{text}\n</{tag}>"


def engineer_briefing(
    spec: PaperSpec,
    attempts: Sequence[Attempt],
    code: ExperimentCode | None,
    guidance: str,
    vram_budget_gb: float | None,
    minutes_per_seed: float,
) -> EngineerBriefing:
    if code is not None:
        code = code.model_copy(update={"notes": _scrub(code.notes, spec)})
    return EngineerBriefing(
        spec=redact_spec(spec),
        attempt=len(attempts) + 1,
        vram_budget_gb=vram_budget_gb,
        minutes_per_seed=minutes_per_seed,
        guidance=_scrub(guidance, spec),
        previous_code=code,
        failures=_failures(spec, attempts),
        audit=_audit(spec, attempts),
    )


def lead_briefing(
    spec: PaperSpec, attempts: Sequence[Attempt], allowed: Sequence[Action], max_attempts: int
) -> LeadBriefing:
    return LeadBriefing(
        spec=redact_spec(spec),
        allowed_actions=list(allowed),
        attempts_used=len(attempts),
        max_attempts=max_attempts,
        failures=_failures(spec, attempts),
        audit=_audit(spec, attempts),
    )


def _failures(spec: PaperSpec, attempts: Sequence[Attempt]) -> list[RunFailure]:
    return [
        RunFailure(
            mode=result.mode,
            seed=result.seed,
            status=result.status,
            peak_vram_gb=result.peak_vram_gb,
            log_tail=_scrub(result.log_tail, spec),
        )
        for result in (attempts[-1].results if attempts else [])
        if result.status is not RunStatus.OK
    ]


def _audit(spec: PaperSpec, attempts: Sequence[Attempt]) -> AuditReport | None:
    audit = attempts[-1].audit if attempts else None
    return redact_audit(audit, spec.hidden, spec.public.metric_unit) if audit else None


def _scrub(text: str, spec: PaperSpec) -> str:
    return scrub(text, spec.hidden, spec.public.metric_unit)
