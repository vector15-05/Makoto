"""What the user is shown about a run. Shared by the commands and the app.

Everything here is worked out from the run folder, so a run can be watched from any window.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from statistics import fmean
from typing import Any

from makoto.graph import ApprovalRequest
from makoto.report import format_difference, format_value
from makoto.schemas import PaperSpec, RunMode, RunResult, RunStatus, ValueSource
from makoto.store import RunInfo, RunStore
from makoto.verdict import FullRunStatus, full_run_status

STEPS = {
    "reader": "Reader",
    "approval": "Approval",
    "engineer": "Engineer",
    "smoke_test": "Smoke test",
    "full_run": "Full run",
    "auditor": "Auditor",
    "report": "Report",
}


class Mark(StrEnum):
    TODO = "todo"
    ACTIVE = "active"
    WAITING = "waiting"  # for the user
    PAUSED = "paused"  # where an interrupted run will continue
    DONE = "done"
    PARTIAL = "partial"
    FAILED = "failed"


@dataclass(frozen=True)
class Line:
    """One line of the activity log."""

    time: datetime
    text: str
    good: bool | None = None


@dataclass(frozen=True)
class Seed:
    number: int
    mark: Mark
    result: RunResult | None = None


@dataclass(frozen=True)
class RunView:
    info: RunInfo
    status: str
    spec: PaperSpec | None
    step: str | None  # what is happening, or what comes next. None if the run is over.
    step_started: datetime
    stages: dict[str, Mark]
    attempt: int
    seeds: list[Seed]
    gpu_seconds: float
    tokens: int
    vram_budget_gb: float | None
    lines: list[Line] = field(default_factory=list)

    @property
    def running(self) -> bool:
        return self.status == "running"

    @property
    def values(self) -> list[float]:
        return [s.result.metric_value for s in self.seeds if s.mark is Mark.DONE and s.result]

    @property
    def mean(self) -> float | None:
        return fmean(self.values) if self.values else None


def view_run(store: RunStore, *, active: bool = False) -> RunView:
    """`active` says a process was just started for this run and may not hold it yet."""
    info, events = store.info, store.events()
    status = store.status()
    if active and status in ("interrupted", "waiting for approval"):
        status = "running"
    step = next_step(events)
    written = sum(event["step"] == "engineer" and "error" not in event for event in events)
    attempt = written + 1 if step == "engineer" else max(written, 1)
    results = run_results(store)
    current = [result for result in results if result.attempt == attempt]
    timed = [e for e in events if not e["step"].startswith("model_")]
    budgets = [e["vram_budget_gb"] for e in events if "vram_budget_gb" in e]
    seeds = _seeds(info, current, active=status == "running" and step == "full_run")
    return RunView(
        info=info,
        status=status,
        spec=store.read_spec(),
        step=step,
        step_started=_time(timed[-1]) if timed else info.started,
        stages=_stages(store, events, step, status, current, info),
        attempt=attempt,
        seeds=seeds,
        gpu_seconds=sum(result.duration_seconds for result in results),
        tokens=sum(
            e["input_tokens"] + e["output_tokens"] for e in events if e["step"] == "model_call"
        ),
        vram_budget_gb=budgets[-1] if budgets else None,
        lines=describe(store, events),
    )


def next_step(events: list[dict[str, Any]]) -> str | None:
    """The step that follows the last finished one. Steps are logged when they end."""
    for event in reversed(events):
        if "error" in event:
            continue  # a step that failed is done again
        match event["step"]:
            case "reader":
                return "approval"
            case "approval":
                return {"feedback": "reader", "approve": "lead"}.get(event["decision"])
            case "lead":
                return event["action"]
            case "engineer":
                return "smoke_test"
            case "smoke_test" | "full_run" | "auditor":
                return "lead"
            case "report":
                return None
    return "reader"


def describe(store: RunStore, events: list[dict[str, Any]]) -> list[Line]:
    """The event log in plain words."""
    last_audit = max((i for i, e in enumerate(events) if e["step"] == "auditor"), default=None)
    unit = spec.public.metric_unit if (spec := store.read_spec()) else None
    lines, attempt, started = [], 0, False
    for index, event in enumerate(events):
        good = None
        took = f" ({duration(event['duration_seconds'])})" if "duration_seconds" in event else ""
        match event:
            case {"step": "model_call"}:
                continue
            case {"step": "full_run"} if "error" not in event:
                continue  # its seeds have lines of their own
            case {"step": "model_error", "agent": agent, "error": error}:
                text, good = f"{agent.capitalize()}: the model call failed ({error})", False
            case {"step": step, "error": error}:
                text, good = f"{STEPS.get(step, step.capitalize())} stopped: {error}", False
            case {"step": "started"}:
                text, started = "Run continued" if started else "Run started", True
            case {"step": "reader"}:
                text = f"Reader extracted the claim{took}"
            case {"step": "approval", "decision": decision}:
                text = {
                    "approve": "You approved the claim",
                    "reject": "You rejected the claim",
                    "feedback": "You sent the claim back with feedback",
                }[decision]
            case {"step": "lead", "action": action}:
                if events[index - 1].get("agent") != "lead":
                    continue  # there was only one option, so nothing was chosen
                text = f"Lead chose the next step: {STEPS[action]}{took}"
            case {"step": "engineer"}:
                attempt += 1
                text = f"Engineer wrote attempt {attempt}{took}"
            case {"step": "smoke_test"}:
                result = store.load_result(attempt, RunMode.SMOKE, 0)
                good = result is not None and result.status is RunStatus.OK
                ended = "passed" if good else f"failed: {_words(result.status) if result else '?'}"
                text = f"Smoke test of attempt {attempt} {ended}{took}"
            case {"step": "seed", "attempt": number, "seed": seed, "status": status}:
                good = status == RunStatus.OK
                result = store.load_result(number, RunMode.FULL, seed)
                value = f": {format_value(result.metric_value, unit)}" if good and result else ""
                text = f"Seed {seed} {'finished' if good else 'failed: ' + _words(status)}"
                text += f"{value}{took}"
            case {"step": "auditor"}:
                # Only the last audit is kept, but any earlier one must have been a rejection.
                audit = store.read_audit() if index == last_audit else None
                good = audit is not None and audit.passed
                ended = "accepted the work" if good else "did not accept the work"
                text = f"Auditor {ended}{took}"
            case {"step": "report"}:
                text = "Report written"
            case {"step": "gpu_budget_exhausted"}:
                text, good = "The GPU time ran out", False
            case {"step": "lead_overruled"}:
                text = "The Lead chose a step that isn't allowed, so the first allowed one is used"
            case {"step": step}:
                text = _words(step).capitalize()
        lines.append(Line(_time(event), text, good))
    return lines


def run_results(store: RunStore) -> list[RunResult]:
    """The saved result of every experiment, in the order they ran."""
    seeds = store.info.settings.seed_list
    runs = [(RunMode.SMOKE, seeds[0]), *((RunMode.FULL, seed) for seed in seeds)]
    written = sum(e["step"] == "engineer" and "error" not in e for e in store.events())
    found = [store.load_result(n, *run) for n in range(1, written + 1) for run in runs]
    return [result for result in found if result]


def approval_rows(request: ApprovalRequest) -> list[tuple[str, str]]:
    """Everything the user should check before any code is written."""
    public, hidden, settings = request.spec.public, request.spec.hidden, request.settings
    target = format_value(hidden.target_value, public.metric_unit)
    direction = "higher" if public.higher_is_better else "lower"
    rows = [
        ("Paper", public.title),
        ("Claim", public.claim),
        ("Metric", f"{public.metric_name} ({direction} is better)"),
        ("Target", f"{target}, from {hidden.source_quote_location}"),
        ("Tolerance", format_difference(hidden.tolerance, public.metric_unit)),
        ("Dataset", public.dataset),
        ("Method", public.method),
    ]
    for item in public.hyperparameters:
        if item.source is ValueSource.ASSUMED:
            rows.append(("Assumption", f"{item.name} = {item.value}"))
    for missing in public.missing_details:
        rows.append(("Assumption", f"{missing.detail}: {missing.assumption}"))
    feasible = "yes" if public.feasible else "NO"
    budget = request.vram_budget_gb
    vram = "" if budget is None else f", {budget:g} GB of VRAM"
    rows += [
        ("Feasible", f"{feasible}. {public.feasibility_reason}"),
        (
            "Estimate",
            f"{public.estimated_vram_gb:g} GB of VRAM, "
            f"{public.estimated_gpu_minutes:g} GPU minutes",
        ),
        (
            "Budget",
            f"{settings.seeds} seeds, {settings.max_gpu_minutes:g} GPU minutes in total, "
            f"up to {settings.max_attempts} attempts{vram}",
        ),
    ]
    return rows + [("Warning", warning) for warning in request.warnings]


def printable(text: str) -> str:
    """Drop control characters, which could otherwise rewrite what the terminal shows."""
    return "".join(c for c in text if c.isprintable() or c == "\n")


def duration(seconds: float) -> str:
    seconds = max(0, round(seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m {seconds % 60:02}s"
    return f"{seconds // 3600}h {seconds % 3600 // 60:02}m"


def _seeds(info: RunInfo, results: list[RunResult], *, active: bool) -> list[Seed]:
    done = {result.seed: result for result in results if result.mode is RunMode.FULL}
    seeds = []
    for number in info.settings.seed_list:
        if result := done.get(number):
            mark = Mark.DONE if result.status is RunStatus.OK else Mark.FAILED
        elif active:
            mark, active = Mark.ACTIVE, False  # they run one after another
        else:
            mark = Mark.TODO
        seeds.append(Seed(number, mark, result))
    return seeds


def _stages(
    store: RunStore,
    events: list[dict[str, Any]],
    step: str | None,
    status: str,
    results: list[RunResult],
    info: RunInfo,
) -> dict[str, Mark]:
    finished = {event["step"] for event in events if "error" not in event}
    stages = {name: Mark.DONE if name in finished else Mark.TODO for name in STEPS}
    if status == "rejected":
        stages["approval"] = Mark.FAILED
    if step == "reader":  # the user sent it back
        stages["approval"] = Mark.TODO

    # These belong to one attempt, so a new attempt starts them again.
    smoke = [r for r in results if r.mode is RunMode.SMOKE]
    full = [r for r in results if r.mode is RunMode.FULL]
    stages |= dict.fromkeys(("smoke_test", "full_run", "auditor"), Mark.TODO)
    if smoke:
        stages["smoke_test"] = Mark.DONE if smoke[0].status is RunStatus.OK else Mark.FAILED
    if full:
        good = sum(result.status is RunStatus.OK for result in full)
        stages["full_run"] = {
            FullRunStatus.SUCCESSFUL: Mark.DONE,
            FullRunStatus.PARTIALLY_SUCCESSFUL: Mark.PARTIAL,
            FullRunStatus.FAILED: Mark.FAILED,
        }[full_run_status(good, info.settings.seeds)]
    order = [event["step"] for event in events if event["step"] in ("engineer", "auditor")]
    if step != "engineer" and order[-1:] == ["auditor"] and (audit := store.read_audit()):
        stages["auditor"] = Mark.DONE if audit.passed else Mark.FAILED

    if step in stages:
        waiting = Mark.WAITING if step == "approval" else Mark.PAUSED
        stages[step] = Mark.ACTIVE if status == "running" and step != "approval" else waiting
    return stages


def _time(event: dict[str, Any]) -> datetime:
    return datetime.fromisoformat(event["time"])


def _words(value: str) -> str:
    return value.replace("_", " ")
