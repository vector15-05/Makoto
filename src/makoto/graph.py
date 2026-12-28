"""The workflow (PRD section 6): workers report back to the Lead, which picks the next step.

A killed step starts again from its beginning when the run is resumed. Steps therefore save slow
work to the run folder as they go, and reuse what they find there.
"""

import dataclasses
import functools
import shutil
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphBubbleUp
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from langsmith import tracing_context

from makoto.agents import Agents, AuditRequest, ReaderRequest
from makoto.agents.briefing import engineer_briefing, lead_briefing
from makoto.policy import Action, allowed_actions
from makoto.redact import approval_warnings, find_target_literals, scrub
from makoto.report import Attempt, RunRecord, build_report
from makoto.runner import Job, Runner, failed_result
from makoto.schemas import ExperimentCode, Model, PaperSpec, RunMode, RunResult, RunStatus
from makoto.state import RunState, Settings, gpu_seconds, progress_of
from makoto.store import RunStore

SMOKE_TIMEOUT_SECONDS = 180


class Decision(StrEnum):
    APPROVE = "approve"
    REJECT = "reject"
    FEEDBACK = "feedback"


class ApprovalRequest(Model):
    """What the user sees before any code is written."""

    spec: PaperSpec
    settings: Settings
    vram_budget_gb: float | None
    warnings: list[str]


class Approval(Model):
    decision: Decision
    feedback: str = ""


def run_workflow(
    store: RunStore,
    agents: Agents,
    runner: Runner,
    *,
    ask: Callable[[ApprovalRequest], Approval],
    notify: Callable[[str], None] = lambda message: None,
) -> None:
    """Start a run, or continue it from wherever it stopped, until it ends."""
    config = {"configurable": {"thread_id": store.run_id}}
    # LangGraph would send run data, target included, to LangSmith if its variables are set.
    with store.lock(), _checkpointer(store.root) as saver, tracing_context(enabled=False):
        store.log_event("started")
        graph = Workflow(store, agents, runner, notify).compile(saver)
        while True:
            snapshot = graph.get_state(config)
            if snapshot.interrupts:
                answer = ask(ApprovalRequest.model_validate(snapshot.interrupts[0].value))
                step: Any = Command(resume=answer.model_dump(mode="json"))
            elif not snapshot.values:
                step = {"run_id": store.run_id, "attempts": []}
            elif snapshot.next:
                step = None
            else:
                return
            # "sync" saves each step before the next one starts. The default saves in the
            # background, so a kill could lose a finished step and repeat a paid model call.
            graph.invoke(step, config, durability="sync")


def pending_approval(store: RunStore) -> ApprovalRequest | None:
    """What a paused run is waiting to have approved."""
    with _checkpointer(store.root) as saver:
        graph = Workflow(store, None, None, print).compile(saver)  # only read, never run
        interrupts = graph.get_state({"configurable": {"thread_id": store.run_id}}).interrupts
    return ApprovalRequest.model_validate(interrupts[0].value) if interrupts else None


# Parts of a step's result that go in the event log. The target must never be one of them.
_LOGGED = ("decision", "action", "vram_budget_gb")


class Workflow:
    """The nodes of the graph for one run."""

    def __init__(
        self, store: RunStore, agents: Agents, runner: Runner, notify: Callable[[str], None]
    ) -> None:
        self.store = store
        self.agents = agents
        self.runner = runner
        self.notify = notify
        self.settings = store.info.settings

    def compile(self, checkpointer: SqliteSaver):
        graph = StateGraph(RunState)
        nodes = {
            "reader": self.reader,
            "approval": self.approval,
            "lead": self.lead,
            "engineer": self.engineer,
            "smoke_test": self.smoke_test,
            "full_run": self.full_run,
            "auditor": self.auditor,
            "report": self.report,
        }
        for name, node in nodes.items():
            graph.add_node(name, self._logged(name, node))

        graph.add_edge(START, "reader")
        graph.add_edge("reader", "approval")
        graph.add_conditional_edges(
            "approval",
            lambda state: state["decision"],
            {Decision.FEEDBACK: "reader", Decision.REJECT: END, Decision.APPROVE: "lead"},
        )
        graph.add_conditional_edges(
            "lead", lambda state: state["action"], {action: action.value for action in Action}
        )
        graph.add_edge("engineer", "smoke_test")
        for worker in ("smoke_test", "full_run", "auditor"):
            graph.add_edge(worker, "lead")
        graph.add_edge("report", END)
        return graph.compile(checkpointer=checkpointer)

    def reader(self, state: RunState) -> RunState:
        # Checked before the first paid call, so a missing GPU is found out for free.
        budget = (
            state["vram_budget_gb"] if "vram_budget_gb" in state else self.runner.vram_budget_gb()
        )
        self.notify("Reader: extracting the claim")
        spec = self.agents.reader(
            ReaderRequest(
                paper_text=self.store.paper_text,
                vram_budget_gb=budget,
                minutes_per_seed=self.settings.minutes_per_seed,
                feedback=state.get("feedback", ""),
                previous_spec=state.get("spec"),
            )
        )
        self.store.write_spec(spec)
        return {"spec": spec.model_dump(mode="json"), "feedback": "", "vram_budget_gb": budget}

    def approval(self, state: RunState) -> RunState:
        # This node runs again from the top after the pause, so nothing before it may have effects.
        spec, budget = _spec(state), state["vram_budget_gb"]
        warnings = approval_warnings(spec)
        if budget is not None and spec.public.estimated_vram_gb > budget:
            warnings.append(
                f"The experiment may need {spec.public.estimated_vram_gb:g} GB of GPU memory, "
                f"but only {budget:g} GB can be used."
            )
        request = ApprovalRequest(
            spec=spec, settings=self.settings, vram_budget_gb=budget, warnings=warnings
        )
        answer = Approval.model_validate(interrupt(request.model_dump(mode="json")))
        return {"decision": answer.decision.value, "feedback": answer.feedback}

    def lead(self, state: RunState) -> RunState:
        spec, attempts = _spec(state), _attempts(state)
        allowed = allowed_actions(progress_of(attempts, self.settings))
        if len(allowed) == 1:
            return {"action": allowed[0].value, "guidance": ""}

        self.notify("Lead: choosing the next step")
        decision = self.agents.lead(
            lead_briefing(spec, attempts, allowed, self.settings.max_attempts)
        )
        action = decision.action
        if action not in allowed:
            action = allowed[0].value
            self.store.log_event("lead_overruled", proposed=decision.action[:100], used=action)
        guidance = scrub(decision.guidance, spec.hidden, spec.public.metric_unit)
        return {"action": str(action), "guidance": guidance}

    def engineer(self, state: RunState) -> RunState:
        attempts = _attempts(state)
        number = len(attempts) + 1
        self.notify(f"Engineer: writing attempt {number}")
        previous = ExperimentCode.model_validate(state["code"]) if "code" in state else None
        code = self.agents.engineer(
            engineer_briefing(
                _spec(state),
                attempts,
                previous,
                state.get("guidance", ""),
                state["vram_budget_gb"],
                self.settings.minutes_per_seed,
            )
        )
        self.store.write_code(number, code)
        attempts.append(Attempt(number=number, changes=code.notes))
        return {"code": code.model_dump(mode="json"), "attempts": _dump(attempts)}

    def smoke_test(self, state: RunState) -> RunState:
        attempts = _attempts(state)
        remaining = self.settings.max_gpu_minutes * 60 - gpu_seconds(attempts)
        timeout = min(SMOKE_TIMEOUT_SECONDS, remaining)
        job = self._job(state, RunMode.SMOKE, self.settings.seed_list[0], timeout)
        self.notify(f"Runner: smoke test of attempt {job.attempt}")
        result = self.store.load_result(job.attempt, job.mode, job.seed)
        if result is None:
            result = self._prepare(job) or self._run(job)
            self.store.save_result(result)
        attempts[-1].results.append(result)
        return {"attempts": _dump(attempts)}

    def full_run(self, state: RunState) -> RunState:
        attempts = _attempts(state)
        budget = self.settings.max_gpu_minutes * 60
        for seed in self.settings.seed_list:
            remaining = budget - gpu_seconds(attempts)
            timeout = min(self.settings.run_timeout_minutes * 60, remaining)
            job = self._job(state, RunMode.FULL, seed, timeout)
            result = self.store.load_result(job.attempt, job.mode, seed)
            if result is None:
                if remaining <= 0:
                    self.store.log_event("gpu_budget_exhausted", seeds_not_run_from=seed)
                    break
                self.notify(f"Runner: full run, seed {seed}")
                result = self._run(job)
                # Saved right away: a resumed run skips every seed that has a result.
                self.store.save_result(result)
                self.store.log_event(
                    "seed",
                    attempt=job.attempt,
                    seed=seed,
                    status=result.status,
                    duration_seconds=round(result.duration_seconds, 3),
                )
            attempts[-1].results.append(result)
        return {"attempts": _dump(attempts)}

    def auditor(self, state: RunState) -> RunState:
        self.notify("Auditor: checking the code and results")
        spec, attempts = _spec(state), _attempts(state)
        code = ExperimentCode.model_validate(state["code"])
        scripts = f"{code.prepare_script}\n{code.experiment_script}"
        audit = self.agents.auditor(
            AuditRequest(
                paper_text=self.store.paper_text,
                spec=spec,
                code=code,
                results=attempts[-1].results,
                target_literals=find_target_literals(scripts, spec.hidden, spec.public.metric_unit),
            )
        )
        self.store.write_audit(audit)
        attempts[-1].audit = audit
        return {"attempts": _dump(attempts)}

    def report(self, state: RunState) -> RunState:
        self.notify("Writing the report")
        info, attempts = self.store.info, _attempts(state)
        commands = []
        if attempts:
            seed = self.settings.seed_list[0]
            job = self._job(state, RunMode.FULL, seed, self.settings.run_timeout_minutes * 60)
            job = dataclasses.replace(job, out=self.store.path / "rerun")
            commands = self.runner.rerun_commands(job, self.store.path)
        record = RunRecord(
            run_id=info.run_id,
            paper=info.paper,
            spec=_spec(state),
            seeds=self.settings.seed_list,
            attempts=attempts,
            usage=self.store.model_usage(),
            rerun_commands=commands,
            demo=info.demo,
        )
        self.store.write_report(build_report(record))
        return {}

    def _job(self, state: RunState, mode: RunMode, seed: int, timeout_seconds: float) -> Job:
        public = _spec(state).public
        attempt = len(state["attempts"])
        return Job(
            attempt=attempt,
            seed=seed,
            mode=mode,
            work=self.store.work_dir(attempt),
            data=self.store.data_dir(ExperimentCode.model_validate(state["code"])),
            out=self.store.out_dir(attempt, mode, seed),
            timeout_seconds=timeout_seconds,
            vram_budget_gb=state["vram_budget_gb"],
            metric_name=public.metric_name,
            metric_unit=public.metric_unit,
        )

    def _prepare(self, job: Job) -> RunResult | None:
        """Prepare the data if needed. Returns a result only if that failed."""
        if self.store.data_is_ready(job.data):
            return None
        _empty_folder(job.data)
        prepared = self.runner.prepare(job.work, job.data, self.settings.run_timeout_minutes * 60)
        if prepared.status is RunStatus.OK:
            self.store.mark_data_ready(job.data)
            return None
        # Preparing uses no GPU, so it costs no GPU time.
        return failed_result(job, prepared.status, 0, f"prepare.py failed:\n{prepared.log}")

    def _run(self, job: Job) -> RunResult:
        _empty_folder(job.out)
        return self.runner.run(job)

    def _logged(self, name: str, node: Callable[[RunState], RunState]):
        """Record how each step ended and how long it took."""

        @functools.wraps(node)
        def logged(state: RunState) -> RunState:
            start = time.monotonic()
            try:
                update = node(state)
            except GraphBubbleUp:  # the pause for approval, not a failure
                raise
            except Exception as error:
                self.store.log_event(name, error=type(error).__name__)
                raise
            details = {key: update[key] for key in _LOGGED if key in update}
            duration = round(time.monotonic() - start, 3)
            self.store.log_event(name, duration_seconds=duration, **details)
            return update

        return logged


@contextmanager
def _checkpointer(root: Path) -> Iterator[SqliteSaver]:
    connection = sqlite3.connect(root / "checkpoints.sqlite", check_same_thread=False, timeout=30)
    try:
        yield SqliteSaver(connection)
    finally:
        connection.close()


def _empty_folder(path: Path) -> None:
    """Remove anything left by a killed run, so old files can't pass as new results."""
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)


def _spec(state: RunState) -> PaperSpec:
    return PaperSpec.model_validate(state["spec"])


def _attempts(state: RunState) -> list[Attempt]:
    return [Attempt.model_validate(attempt) for attempt in state["attempts"]]


def _dump(attempts: list[Attempt]) -> list[dict[str, Any]]:
    return [attempt.model_dump(mode="json") for attempt in attempts]
