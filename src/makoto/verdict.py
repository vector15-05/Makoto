"""Turn results into a verdict (PRD section 10). No model is involved."""

from collections.abc import Sequence
from enum import StrEnum
from statistics import fmean, stdev

from pydantic import Field

from makoto.schemas import AuditReport, Model, PaperSpec, RunMode, RunResult, RunStatus

MIN_SUCCESSFUL_SEEDS = 2
PARTIAL_FACTOR = 3


class Verdict(StrEnum):
    REPRODUCED = "reproduced"
    PARTLY_REPRODUCED = "partly_reproduced"
    NOT_REPRODUCED = "not_reproduced"
    INCONCLUSIVE = "inconclusive"


class FullRunStatus(StrEnum):
    SUCCESSFUL = "successful"
    PARTIALLY_SUCCESSFUL = "partially_successful"
    FAILED = "failed"


class Outcome(Model):
    """The verdict and the numbers behind it. Values use the metric's unit."""

    verdict: Verdict
    reason: str
    full_run_status: FullRunStatus | None = Field(description="None if no full run was started.")
    seeds_requested: int
    seeds_successful: int
    mean: float | None = None
    standard_deviation: float | None = None
    shortfall: float | None = Field(
        default=None, description="How much worse the mean is than the target; negative if better."
    )
    warnings: list[str] = Field(default_factory=list)


def full_run_status(successful: int, requested: int) -> FullRunStatus:
    if not 0 <= successful <= requested or requested == 0:
        raise ValueError(f"{successful} successful seeds out of {requested} is impossible")
    if successful == requested:
        return FullRunStatus.SUCCESSFUL
    return FullRunStatus.PARTIALLY_SUCCESSFUL if successful else FullRunStatus.FAILED


def select_full_runs(
    results: Sequence[RunResult], *, attempt: int, seeds: Sequence[int]
) -> list[RunResult]:
    """Full-run results for one attempt, in seed order. Each seed may appear only once."""
    by_seed: dict[int, RunResult] = {}
    for result in results:
        if result.attempt != attempt or result.mode is not RunMode.FULL:
            continue
        if result.seed in by_seed or result.seed not in seeds:
            raise ValueError(f"unexpected or repeated result for seed {result.seed}")
        by_seed[result.seed] = result
    return [by_seed[seed] for seed in seeds if seed in by_seed]


def decide_verdict(
    spec: PaperSpec,
    results: Sequence[RunResult],
    *,
    attempt: int,
    seeds: Sequence[int],
    audit: AuditReport | None,
) -> Outcome:
    """Apply the verdict rules to one attempt. `audit` must be that attempt's audit."""
    runs = select_full_runs(results, attempt=attempt, seeds=seeds)
    unit = spec.public.metric_unit
    values = []
    for run in runs:
        if run.status is RunStatus.OK:
            if run.metric_unit is not unit:
                raise ValueError(f"seed {run.seed} was measured in the wrong unit")
            values.append(run.metric_value)

    target, tolerance = spec.hidden.target_value, spec.hidden.tolerance
    mean = fmean(values) if values else None
    shortfall = None
    if mean is not None:
        shortfall = target - mean if spec.public.higher_is_better else mean - target

    warnings = []
    if len(values) >= 2 and len(set(values)) == 1:
        warnings.append(
            "Every seed gave exactly the same value. The seed may be unused, "
            "or the result may not come from real training."
        )

    # Subtraction leaves rounding error in proportion to its inputs: 98.4 - 97.9 is not quite 0.5.
    margin = 1e-9 * max(abs(target), abs(mean or 0), tolerance)
    if shortfall is not None and -shortfall > PARTIAL_FACTOR * tolerance + margin:
        warnings.append(
            f"The mean beats the target by more than {PARTIAL_FACTOR} times the tolerance. "
            "This often means data leakage or a different evaluation setup."
        )

    if not values:
        verdict, reason = Verdict.INCONCLUSIVE, "No full run succeeded."
    elif len(values) < MIN_SUCCESSFUL_SEEDS:
        verdict = Verdict.INCONCLUSIVE
        reason = f"Fewer than {MIN_SUCCESSFUL_SEEDS} seeds succeeded."
    elif audit is None:
        verdict, reason = Verdict.INCONCLUSIVE, "The result was not audited."
    elif not audit.passed:
        verdict, reason = Verdict.INCONCLUSIVE, "The audit did not pass."
    elif shortfall <= tolerance + margin:
        verdict = Verdict.REPRODUCED
        reason = "The mean meets the target, or falls short by no more than the tolerance."
    elif shortfall <= PARTIAL_FACTOR * tolerance + margin:
        verdict = Verdict.PARTLY_REPRODUCED
        reason = (
            "The mean falls short by more than the tolerance, "
            f"but by no more than {PARTIAL_FACTOR} times it."
        )
    else:
        verdict = Verdict.NOT_REPRODUCED
        reason = f"The mean falls short by more than {PARTIAL_FACTOR} times the tolerance."

    return Outcome(
        verdict=verdict,
        reason=reason,
        full_run_status=full_run_status(len(values), len(seeds)) if runs else None,
        seeds_requested=len(seeds),
        seeds_successful=len(values),
        mean=mean,
        standard_deviation=stdev(values) if len(values) >= 2 else None,
        shortfall=shortfall,
        warnings=warnings,
    )
