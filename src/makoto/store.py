"""The run folder (PRD section 11). All reading and writing of run files happens here.

Only `data/`, `work/` and `out/` are ever shown to generated code. Results are kept outside
them, so an experiment can't forge the result of a seed.
"""

import fcntl
import hashlib
import json
import os
import re
import secrets
import shutil
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

from makoto.errors import MakotoError
from makoto.redact import redact_spec
from makoto.report import ModelUsage, Report, render_markdown
from makoto.schemas import AuditReport, ExperimentCode, Model, PaperSpec, RunMode, RunResult
from makoto.state import Settings

_RUN_ID = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")


class StoreError(MakotoError):
    pass


class RunInfo(Model):
    run_id: str
    paper: str
    started: datetime
    demo: bool
    audited: bool = True  # only a benchmark can turn the Auditor off
    settings: Settings


class RunStore:
    def __init__(self, root: Path, run_id: str) -> None:
        # Run IDs come from the command line, so they must not be able to name another folder.
        if not _RUN_ID.fullmatch(run_id):
            raise StoreError(f"{run_id!r} is not a valid run ID.")
        self.root = root
        self.run_id = run_id
        self.path = root / run_id

    @classmethod
    def create(
        cls,
        root: Path,
        *,
        paper: str,
        text: str,
        settings: Settings,
        demo: bool = False,
        audited: bool = True,
    ) -> Self:
        started = datetime.now(UTC)
        store = cls(root, f"{started:%Y%m%d-%H%M%S}-{secrets.token_hex(2)}")
        store.path.mkdir(parents=True)
        (store.path / "paper.txt").write_text(text, encoding="utf-8")
        info = RunInfo(
            run_id=store.run_id,
            paper=paper,
            started=started,
            demo=demo,
            audited=audited,
            settings=settings,
        )
        _write(store.path / "run.json", info.model_dump_json(indent=2))
        return store

    @classmethod
    def open(cls, root: Path, run_id: str) -> Self:
        store = cls(root, run_id)
        if not (store.path / "run.json").is_file():
            raise StoreError(f"There is no run called {run_id}.")
        return store

    @classmethod
    def all(cls, root: Path) -> list[Self]:
        """Every run, newest first."""
        names = sorted((path.parent.name for path in root.glob("*/run.json")), reverse=True)
        return [cls(root, name) for name in names if _RUN_ID.fullmatch(name)]

    @contextmanager
    def lock(self) -> Iterator[None]:
        """Hold the run, so two terminals can't work on it. A killed process lets go of it."""
        with self._lock_file.open("a+") as file:
            for wait in (0.05, 0.1, 0.2, None):  # status() can hold the lock for a moment
                try:
                    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if wait is None:
                        message = f"Run {self.run_id} is already active elsewhere."
                        raise StoreError(message) from None
                    time.sleep(wait)
            file.truncate(0)
            file.write(str(os.getpid()))
            file.flush()
            yield

    def worker_pid(self) -> int | None:
        """The process working on this run, if there is one."""
        if not self._is_locked():
            return None  # the number in the file is out of date
        text = self._lock_file.read_text()
        return int(text) if text.isdecimal() else None

    @property
    def console_log(self) -> Path:
        """What a run started from the app last printed. It can show the target."""
        return self.path / "console.log"

    @property
    def _lock_file(self) -> Path:
        return self.path / ".lock"

    @property
    def info(self) -> RunInfo:
        return RunInfo.model_validate_json((self.path / "run.json").read_text(encoding="utf-8"))

    @property
    def paper_text(self) -> str:
        return (self.path / "paper.txt").read_text(encoding="utf-8")

    def write_spec(self, spec: PaperSpec) -> None:
        """The public file is the redacted version, so it is safe to show to other agents."""
        _write(self.path / "spec.public.json", redact_spec(spec).model_dump_json(indent=2))
        _write(self.path / "spec.hidden.json", spec.hidden.model_dump_json(indent=2))

    def write_code(self, attempt: int, code: ExperimentCode) -> None:
        """Start an attempt's folder, removing anything an interrupted try left behind."""
        shutil.rmtree(self._attempt(attempt), ignore_errors=True)
        work = self.work_dir(attempt)
        work.mkdir(parents=True)
        _write(work / "prepare.py", code.prepare_script)
        _write(work / "experiment.py", code.experiment_script)

    def work_dir(self, attempt: int) -> Path:
        return self._attempt(attempt) / "work"

    def data_dir(self, code: ExperimentCode) -> Path:
        """Data belongs to one exact prepare.py. A changed script gets a new folder."""
        digest = hashlib.sha256(code.prepare_script.encode()).hexdigest()[:16]
        return self.path / "data" / digest

    def data_is_ready(self, data: Path) -> bool:
        return data.is_dir() and _done_marker(data).exists()

    def mark_data_ready(self, data: Path) -> None:
        _done_marker(data).touch()

    def out_dir(self, attempt: int, mode: RunMode, seed: int) -> Path:
        return self._attempt(attempt) / "out" / f"{mode}-{seed}"

    def save_result(self, result: RunResult) -> None:
        path = self._result(result.attempt, result.mode, result.seed)
        path.parent.mkdir(exist_ok=True)
        _write(path, result.model_dump_json(indent=2))

    def load_result(self, attempt: int, mode: RunMode, seed: int) -> RunResult | None:
        path = self._result(attempt, mode, seed)
        if not path.exists():
            return None
        return RunResult.model_validate_json(path.read_text(encoding="utf-8"))

    def read_spec(self) -> PaperSpec | None:
        """The spec as the user may see it: the target is there, but scrubbed from the text."""
        paths = [self.path / f"spec.{part}.json" for part in ("public", "hidden")]
        if not all(path.exists() for path in paths):
            return None
        public, hidden = (json.loads(path.read_text(encoding="utf-8")) for path in paths)
        return PaperSpec.model_validate({"public": public, "hidden": hidden})

    def read_audit(self) -> AuditReport | None:
        path = self.path / "audit.json"
        if not path.exists():
            return None
        return AuditReport.model_validate_json(path.read_text(encoding="utf-8"))

    def write_audit(self, audit: AuditReport) -> None:
        _write(self.path / "audit.json", audit.model_dump_json(indent=2))

    def write_report(self, report: Report) -> None:
        # report.json goes last, because its presence marks the run as finished.
        _write(self.path / "report.md", render_markdown(report))
        _write(self.path / "report.json", report.model_dump_json(indent=2))

    def read_report(self) -> str:
        path = self.path / "report.md"
        if not path.exists():
            raise StoreError(f"Run {self.run_id} has no report yet. Its status: {self.status()}.")
        return path.read_text(encoding="utf-8")

    def log_event(self, step: str, **details: Any) -> None:
        """Add one line to events.jsonl. Never pass the target."""
        event = {"time": datetime.now(UTC).isoformat(), "step": step, **details}
        with (self.path / "events.jsonl").open("a+b") as file:
            # A kill can cut the last line short. Keep the next event on its own line.
            if file.tell() and os.pread(file.fileno(), 1, file.tell() - 1) != b"\n":
                file.write(b"\n")
            file.write(json.dumps(event).encode() + b"\n")

    def events(self) -> list[dict[str, Any]]:
        path = self.path / "events.jsonl"
        events = []
        for line in path.read_bytes().splitlines() if path.exists() else []:
            try:
                events.append(json.loads(line))
            except ValueError:
                continue  # cut short by a kill
        return events

    def model_usage(self) -> ModelUsage:
        """Tokens used so far, also before an interruption. Prices are not known to Makoto."""
        calls = [event for event in self.events() if event["step"] == "model_call"]
        return ModelUsage(
            input_tokens=sum(call["input_tokens"] for call in calls),
            output_tokens=sum(call["output_tokens"] for call in calls),
            cost_usd=None if calls else 0,
        )

    def status(self) -> str:
        """The verdict, or where an unfinished run stands."""
        path = self.path / "report.json"
        if path.exists():
            verdict = Report.model_validate_json(path.read_text(encoding="utf-8")).outcome.verdict
            return verdict.replace("_", " ")
        steps = [event for event in self.events() if event["step"] in ("reader", "approval")]
        if steps and steps[-1].get("decision") == "reject":
            return "rejected"
        if self._is_locked():
            return "running"
        if steps and steps[-1]["step"] == "reader" and "error" not in steps[-1]:
            return "waiting for approval"
        return "interrupted"

    def _is_locked(self) -> bool:
        if not self._lock_file.exists():
            return False
        with self._lock_file.open() as file:
            try:
                fcntl.flock(file, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
        return False

    def _attempt(self, attempt: int) -> Path:
        return self.path / "attempts" / str(attempt)

    def _result(self, attempt: int, mode: RunMode, seed: int) -> Path:
        return self._attempt(attempt) / "results" / f"{mode}-{seed}.json"


def _done_marker(data: Path) -> Path:
    # Next to the folder, not in it, because prepare.py can write inside.
    return data.with_name(data.name + ".done")


def _write(path: Path, text: str) -> None:
    """Write in one step, so a kill never leaves half a file under the final name."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)
