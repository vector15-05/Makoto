"""Build report.json and render report.md from the same data (PRD section 11)."""

from collections.abc import Iterable, Sequence

from pydantic import Field

from makoto.schemas import (
    AuditReport,
    MetricUnit,
    Model,
    PaperSpec,
    RunResult,
    RunStatus,
    Severity,
    ValueSource,
)
from makoto.verdict import Outcome, Verdict, decide_verdict, select_full_runs


class Attempt(Model):
    """One version of the experiment code, with everything that happened to it."""

    number: int = Field(ge=1)
    changes: str = Field(description="The Engineer's notes: what was written or changed, and why.")
    results: list[RunResult] = Field(default_factory=list)
    audit: AuditReport | None = None


class ModelUsage(Model):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost_usd: float | None = Field(default=None, ge=0, description="None if pricing is unknown.")


class RunRecord(Model):
    """The saved data a report is built from."""

    run_id: str
    paper: str
    spec: PaperSpec
    seeds: list[int] = Field(min_length=1)
    attempts: list[Attempt] = Field(default_factory=list)
    usage: ModelUsage = ModelUsage()
    rerun_commands: list[str] = Field(default_factory=list)
    demo: bool = False


class Report(Model):
    """The contents of report.json. Contains the target, so never mount it in the sandbox."""

    record: RunRecord
    outcome: Outcome
    gpu_minutes: float
    limits: list[str]


def build_report(record: RunRecord) -> Report:
    """Judge the last attempt, which is the final version of the code."""
    last = record.attempts[-1] if record.attempts else None
    outcome = decide_verdict(
        record.spec,
        last.results if last else [],
        attempt=last.number if last else 1,
        seeds=record.seeds,
        audit=last.audit if last else None,
    )
    seconds = sum(result.duration_seconds for a in record.attempts for result in a.results)
    return Report(
        record=record,
        outcome=outcome,
        gpu_minutes=seconds / 60,
        limits=_limits(record.spec, outcome),
    )


def render_markdown(report: Report) -> str:
    record, outcome = report.record, report.outcome
    public, hidden = record.spec.public, record.spec.hidden
    unit = public.metric_unit
    last = record.attempts[-1] if record.attempts else None

    lines = [
        f"# {_inline(public.title)}",
        "",
        f"**Verdict: {_words(outcome.verdict)}.** {outcome.reason}",
        "",
    ]
    if record.demo:
        lines += [
            "> **Demo:** the paper is made up and the agents are scripted. "
            "The measured values are real.",
            "",
        ]
    if outcome.verdict is Verdict.NOT_REPRODUCED:
        lines += [
            "This does not prove the paper is wrong. The gap could come from a detail the paper "
            "leaves out, a deviation listed below, or a mistake in this reproduction.",
            "",
        ]
    elif outcome.verdict is Verdict.INCONCLUSIVE:
        lines += ["This run says nothing either way about the paper's claim.", ""]
    for warning in outcome.warnings:
        lines += [f"> **Warning:** {warning}", ""]

    lines += ["## Claim", "", _inline(public.claim), ""]
    lines += [f"- Paper: {_inline(record.paper)}"]
    lines += [f"- Source: {_inline(hidden.source_quote_location)}", ""]

    direction = "higher" if public.higher_is_better else "lower"
    lines += ["## Result", ""]
    lines += _table(
        ("Measure", "Value"),
        [
            ("Metric", f"{public.metric_name} ({direction} is better)"),
            ("Target", format_value(hidden.target_value, unit)),
            ("Tolerance", format_difference(hidden.tolerance, unit)),
            ("Measured mean", format_value(outcome.mean, unit)),
            ("Standard deviation", format_difference(outcome.standard_deviation, unit)),
            ("Full run", _full_run_text(outcome)),
        ],
    )
    runs = select_full_runs(last.results, attempt=last.number, seeds=record.seeds) if last else []
    if runs:
        lines += _table(
            ("Seed", "Status", "Value", "Peak VRAM", "Why it failed"),
            [
                (
                    str(run.seed),
                    _words(run.status),
                    format_value(run.metric_value, unit),
                    "n/a" if run.peak_vram_gb is None else f"{run.peak_vram_gb:.2f} GB",
                    "" if run.status is RunStatus.OK else _last_line(run.log_tail),
                )
                for run in runs
            ]
            + [
                (str(seed), "not run", "n/a", "n/a", "The run stopped before this seed.")
                for seed in record.seeds
                if seed not in {run.seed for run in runs}
            ],
        )

    lines += ["## Assumptions", ""]
    assumptions = [
        f"{item.name} = {item.value} (not stated in the paper)" for item in _assumed(record.spec)
    ] + [f"{item.detail}: {item.assumption}" for item in public.missing_details]
    lines += _bullets(assumptions, empty="None were needed.")

    lines += ["## Audit", ""]
    if last is None or last.audit is None:
        lines += ["The final code was not audited.", ""]
    else:
        audit = last.audit
        lines += [
            f"The audit {'passed' if audit.passed else 'did not pass'}.",
            "",
            f"- Faithful to the paper: {_yes_no(audit.faithful_to_paper)}",
            f"- Data leakage found: {_yes_no(audit.leakage_found)}",
            f"- Hardcoded results found: {_yes_no(audit.hardcoding_found)}",
            "",
        ]
        if audit.issues:
            issues = sorted(audit.issues, key=lambda issue: issue.severity is Severity.MINOR)
            lines += _table(
                ("Severity", "Issue", "Evidence"),
                [(issue.severity.value, issue.description, issue.evidence) for issue in issues],
            )

    lines += ["## Attempts", ""]
    if record.attempts:
        lines += _table(
            ("Attempt", "What changed", "What failed"),
            [(str(a.number), a.changes, _failures(a)) for a in record.attempts],
        )
    else:
        lines += ["No code was written.", ""]

    usage = record.usage
    cost = "unknown" if usage.cost_usd is None else f"${usage.cost_usd:.2f}"
    lines += [
        "## Cost",
        "",
        f"- GPU time: {report.gpu_minutes:.1f} minutes",
        f"- Model tokens: {usage.input_tokens:,} in, {usage.output_tokens:,} out",
        f"- Model cost: {cost}",
        "",
        "## Limits",
        "",
        *_bullets(report.limits),
        "## Run it again",
        "",
    ]
    if last is None:
        lines += ["There is no code to run."]
    else:
        origin = (
            "It ships with Makoto, so it is safe to run directly."
            if record.demo
            else "It was written by a model, so run it in the sandbox image "
            "and not directly on your machine."
        )
        lines += [f"The final code is in `attempts/{last.number}/work/`. {origin}"]
        if record.rerun_commands:
            lines += ["", "From this run's folder:", "", "```sh", *record.rerun_commands, "```"]
    return "\n".join(lines) + "\n"


def _limits(spec: PaperSpec, outcome: Outcome) -> list[str]:
    limits = [
        "Only one claim from the paper was tested.",
        f"The result rests on {outcome.seeds_successful} successful "
        f"{'seed' if outcome.seeds_successful == 1 else 'seeds'}, "
        "which is too few for strong statistical conclusions.",
    ]
    assumptions = len(_assumed(spec)) + len(spec.public.missing_details)
    if assumptions:
        limits.append(
            f"The paper left out details, so the experiment relies on {assumptions} "
            f"{'assumption' if assumptions == 1 else 'assumptions'} and may deviate from it."
        )
    return limits


def _assumed(spec: PaperSpec):
    return [item for item in spec.public.hyperparameters if item.source is ValueSource.ASSUMED]


def _failures(attempt: Attempt) -> str:
    failures = [
        f"{_words(result.mode)} run, seed {result.seed}: {_words(result.status)}"
        for result in attempt.results
        if result.status is not RunStatus.OK
    ]
    if attempt.audit and not attempt.audit.passed:
        blockers = [
            issue.description
            for issue in attempt.audit.issues
            if issue.severity is Severity.BLOCKER
        ]
        failures.append("audit: " + ("; ".join(blockers) or "did not pass"))
    return "; ".join(failures) or "nothing"


def _full_run_text(outcome: Outcome) -> str:
    if outcome.full_run_status is None:
        return "not started"
    count = f"{outcome.seeds_successful} of {outcome.seeds_requested} seeds"
    return f"{_words(outcome.full_run_status)}: {count}"


def format_value(number: float | None, unit: MetricUnit) -> str:
    if number is None:
        return "n/a"
    if unit is MetricUnit.PERCENT:
        return f"{number:.6g}%"
    return f"{number:.6g} ({unit.value})"


def format_difference(number: float | None, unit: MetricUnit) -> str:
    """A gap between two percentages is in percentage points, not percent."""
    if number is not None and unit is MetricUnit.PERCENT:
        return f"{number:.6g} percentage {'point' if number == 1 else 'points'}"
    return format_value(number, unit)


def _words(value: str) -> str:
    return value.replace("_", " ")


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


def _inline(text: str) -> str:
    """Untrusted text on one line, so it can't add headings or break out of its place."""
    return " ".join(text.split())


def _last_line(log: str) -> str:
    lines = [line for line in log.splitlines() if line.strip()]
    return lines[-1] if lines else "no log output"


def _bullets(items: Iterable[str], empty: str = "None.") -> list[str]:
    return [*([f"- {_inline(item)}" for item in items] or [empty]), ""]


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    def row(cells: Sequence[str]) -> str:
        return "| " + " | ".join(_inline(cell).replace("|", "\\|") for cell in cells) + " |"

    return [row(header), row(["---"] * len(header)), *map(row, rows), ""]
