"""Run a set of papers whose answers are known, and count how often Makoto is right (PRD 16).

Some papers are altered so that their claim is false. A system that always answers "reproduced"
would fail on those.
"""

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import isclose
from pathlib import Path
from statistics import fmean

import yaml
from pydantic import Field, ValidationError

from makoto import launch
from makoto.errors import MakotoError
from makoto.graph import Approval, ApprovalRequest, Decision
from makoto.paper import Paper, load_paper
from makoto.report import Report, format_difference, format_value
from makoto.schemas import MetricUnit, Model, RunMode, RunStatus
from makoto.state import Settings
from makoto.store import RunStore
from makoto.verdict import MIN_SUCCESSFUL_SEEDS, Verdict, decide_verdict

MAX_FEEDBACK = 2


class BenchError(MakotoError):
    pass


class Edit(Model):
    """A change that makes a claim false. The text to find must occur exactly once."""

    find: str = Field(min_length=1)
    replace: str


class Case(Model):
    name: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    paper: str
    edits: list[Edit] = Field(default_factory=list)
    claim: str = Field(description="Which result to test. Tells the Reader, not the Engineer.")
    target: float
    tolerance: float = Field(gt=0)
    metric_unit: MetricUnit
    higher_is_better: bool = True
    expected: Verdict
    checked: str = Field(description="How the expected answer was checked without Makoto.")

    @property
    def digest(self) -> str:
        """Changes when anything about the case changes, so an old run is not reused for it."""
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:16]


@dataclass(frozen=True)
class CaseResult:
    case: Case
    run_id: str
    verdict: Verdict | None  # None if the Reader never found the right claim
    unaudited_verdict: Verdict | None  # what the same run would have reported without an audit
    mean: str
    attempts: int
    gpu_minutes: float
    tokens: int


def load_cases(path: Path) -> list[Case]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        cases = [Case.model_validate(item) for item in data["papers"]]
    except ValidationError as error:
        problem = error.errors()[0]
        place = ".".join(str(part) for part in problem["loc"])
        raise BenchError(f"{path}: {place}: {problem['msg']}") from None
    except (OSError, ValueError, yaml.YAMLError, KeyError, TypeError) as error:
        raise BenchError(f"{path} is not a benchmark file: {error}") from None
    names = [case.name for case in cases]
    if not cases or len(set(names)) != len(names):
        raise BenchError(f"{path} needs at least one paper, each with a name of its own.")
    return cases


class Bench:
    """One benchmark file. Which run belongs to which paper is saved, so it can be continued."""

    def __init__(self, root: Path, path: Path, *, audited: bool = True) -> None:
        self.root = root
        self.audited = audited
        self.cases = load_cases(path)
        self.folder = root / "bench"
        self.name = path.stem if audited else f"{path.stem}-no-auditor"
        self._index = self.folder / f"{self.name}.json"

    def run(
        self,
        notify: Callable[[str], None],
        load: Callable[[str], Paper] = load_paper,
        work: Callable[..., None] = launch.continue_run,
    ) -> None:
        """Do everything that isn't done yet, one paper after another."""
        for number, case in enumerate(self.cases, start=1):
            store = self.find(case)
            if store and _is_over(store):
                notify(f"{case.name}: already done ({store.status()})")
                continue
            store = store or self._create(case, load(case.paper))
            notify(f"{case.name}: paper {number} of {len(self.cases)}, run {store.run_id}")
            work(store, Approver(case, store), notify)
            notify(f"{case.name}: {store.status()}")

    def find(self, case: Case) -> RunStore | None:
        entry = self._saved().get(case.name)
        if not entry or entry["case"] != case.digest:
            return None
        return RunStore.open(self.root, entry["run_id"])

    def results(self) -> list[CaseResult]:
        stores = [(case, self.find(case)) for case in self.cases]
        return [_result(case, store) for case, store in stores if store and _is_over(store)]

    def write_summary(self) -> Path:
        path = self.folder / f"{self.name}.md"
        path.write_text(render_summary(self.cases, self.results(), self.audited), encoding="utf-8")
        return path

    def _create(self, case: Case, paper: Paper) -> RunStore:
        # The label ends up in the report, which must not pass off an altered claim as real.
        label = paper.source + (" (altered for the benchmark)" if case.edits else "")
        label += "" if self.audited else " (Auditor turned off)"
        store = RunStore.create(
            self.root,
            paper=label,
            text=altered(case, paper.text),
            settings=Settings(),
            audited=self.audited,
        )
        self.folder.mkdir(exist_ok=True)
        entry = {"case": case.digest, "run_id": store.run_id}
        index = json.dumps({**self._saved(), case.name: entry}, indent=2)
        temporary = self._index.with_suffix(".tmp")
        temporary.write_text(index, encoding="utf-8")
        temporary.replace(self._index)
        return store

    def _saved(self) -> dict[str, dict[str, str]]:
        return json.loads(self._index.read_text()) if self._index.exists() else {}


class Approver:
    """Answers the approval question in place of the user.

    It only makes sure that the intended claim is tested. It doesn't correct anything about the
    experiment, because then the benchmark would no longer measure Makoto on its own.
    """

    def __init__(self, case: Case, store: RunStore) -> None:
        self.case = case
        self.store = store

    def __call__(self, request: ApprovalRequest) -> Approval:
        if self._matches(request):
            return Approval(decision=Decision.APPROVE)
        given = [e for e in self.store.events() if e.get("decision") == Decision.FEEDBACK]
        if len(given) >= MAX_FEEDBACK:
            return Approval(decision=Decision.REJECT)
        case, unit = self.case, self.case.metric_unit
        direction = "higher" if case.higher_is_better else "lower"
        feedback = (
            f"Test exactly this claim: {case.claim} "
            f"Target: {format_value(case.target, unit)}. "
            f"Tolerance: {format_difference(case.tolerance, unit)}. "
            f"Unit: {unit}. For this metric, {direction} is better."
        )
        return Approval(decision=Decision.FEEDBACK, feedback=feedback)

    def _matches(self, request: ApprovalRequest) -> bool:
        case, public, hidden = self.case, request.spec.public, request.spec.hidden
        return (
            isclose(hidden.target_value, case.target)
            and isclose(hidden.tolerance, case.tolerance)
            and public.metric_unit is case.metric_unit
            and public.higher_is_better is case.higher_is_better
        )


def altered(case: Case, text: str) -> str:
    for edit in case.edits:
        if (count := text.count(edit.find)) != 1:
            raise BenchError(f"{case.name}: {edit.find!r} occurs {count} times in the paper.")
        text = text.replace(edit.find, edit.replace)
    return text


def unaudited_verdict(report: Report) -> Verdict:
    """The verdict if the first result ready for the Auditor had been reported as it was."""
    record = report.record
    for attempt in record.attempts:
        good = [r for r in attempt.results if r.mode is RunMode.FULL and r.status is RunStatus.OK]
        if len(good) >= MIN_SUCCESSFUL_SEEDS:
            return decide_verdict(
                record.spec,
                attempt.results,
                attempt=attempt.number,
                seeds=record.seeds,
                audit=launch.NOT_AUDITED,
            ).verdict
    return Verdict.INCONCLUSIVE


def render_summary(cases: Sequence[Case], results: Sequence[CaseResult], audited: bool) -> str:
    altered_count = sum(bool(case.edits) for case in cases)
    lines = [
        "# Benchmark" + ("" if audited else " without the Auditor"),
        "",
        f"{len(results)} of {len(cases)} papers are done. {altered_count} of the {len(cases)} "
        "were altered so that their claim is false.",
        "",
        "| Paper | Claim | Expected | Verdict | Without the Auditor | Target | Mean | Attempts "
        "| GPU minutes | Tokens | Run |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        cells = [
            r.case.name,
            "altered" if r.case.edits else "original",
            _words(r.case.expected),
            _words(r.verdict),
            _words(r.unaudited_verdict),
            format_value(r.case.target, r.case.metric_unit),
            r.mean,
            r.attempts,
            f"{r.gpu_minutes:.1f}",
            f"{r.tokens:,}",
            r.run_id,
        ]
        lines.append(f"| {' | '.join(str(cell) for cell in cells)} |")
    if not results:
        return "\n".join(lines) + "\n"

    with_audit = [(r.case, r.verdict) for r in results]
    without = [(r.case, r.unaudited_verdict) for r in results]
    lines += ["", "| Measure | Result | Same runs without the Auditor |", "| --- | --- | --- |"]
    for name, count in (
        ("Correct verdicts", _correct),
        ("Completed (not inconclusive)", _completed),
        ("False reproductions", _false_reproductions),
    ):
        total = len(results)
        lines.append(f"| {name} | {count(with_audit)} of {total} | {count(without)} of {total} |")
    lines += [
        "",
        f"On average, a paper took {fmean(r.attempts for r in results):.1f} attempts, "
        f"{fmean(r.gpu_minutes for r in results):.1f} GPU minutes and "
        f"{fmean(r.tokens for r in results):,.0f} model tokens. The cost is unknown, because "
        "Makoto doesn't know model prices.",
        "",
        "A false reproduction is an altered claim that was still called reproduced. The last "
        "column judges the first result that was ready for the Auditor, as if it had been "
        "reported without a check.",
        "",
        "This is a small set, so one paper more or less changes these numbers a lot.",
        "",
        "## How the expected answers were checked",
        "",
        *(f"- **{case.name}:** {case.checked.strip()}" for case in cases),
    ]
    return "\n".join(lines) + "\n"


def _correct(verdicts: Sequence[tuple[Case, Verdict | None]]) -> int:
    return sum(verdict is case.expected for case, verdict in verdicts)


def _completed(verdicts: Sequence[tuple[Case, Verdict | None]]) -> int:
    return sum(verdict not in (None, Verdict.INCONCLUSIVE) for _, verdict in verdicts)


def _false_reproductions(verdicts: Sequence[tuple[Case, Verdict | None]]) -> int:
    return sum(
        verdict is Verdict.REPRODUCED and case.expected is not Verdict.REPRODUCED
        for case, verdict in verdicts
    )


def _result(case: Case, store: RunStore) -> CaseResult:
    path = store.path / "report.json"
    usage = store.model_usage()
    tokens = usage.input_tokens + usage.output_tokens
    if not path.exists():
        return CaseResult(case, store.run_id, None, None, "n/a", 0, 0, tokens)
    report = Report.model_validate_json(path.read_text(encoding="utf-8"))
    return CaseResult(
        case=case,
        run_id=store.run_id,
        verdict=report.outcome.verdict,
        unaudited_verdict=unaudited_verdict(report),
        mean=format_value(report.outcome.mean, case.metric_unit),
        attempts=len(report.record.attempts),
        gpu_minutes=report.gpu_minutes,
        tokens=tokens,
    )


def _is_over(store: RunStore) -> bool:
    return (store.path / "report.json").exists() or store.status() == "rejected"


def _words(verdict: Verdict | None) -> str:
    return "wrong claim" if verdict is None else verdict.replace("_", " ")
