"""Start, continue and stop runs. Shared by the commands and the app."""

import dataclasses
import os
import signal
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from pydantic import ValidationError

from makoto.agents.real import real_agents
from makoto.config import load_config
from makoto.demo import PAPER, PAPER_TEXT, DemoRunner, demo_agents
from makoto.errors import MakotoError
from makoto.graph import Approval, ApprovalRequest, Decision, run_workflow
from makoto.models import ModelClient
from makoto.paper import load_paper
from makoto.runner import DockerRunner
from makoto.schemas import AuditIssue, AuditReport, Severity
from makoto.state import Settings
from makoto.store import RunStore

LETTERS = {"a": Decision.APPROVE, "r": Decision.REJECT, "f": Decision.FEEDBACK}

# Stands in for an audit when a benchmark turns the Auditor off.
NOT_AUDITED = AuditReport(
    passed=True,
    issues=[
        AuditIssue(
            severity=Severity.MINOR,
            description="The Auditor was turned off for the benchmark, so nothing was checked.",
            evidence="",
        )
    ],
    faithful_to_paper=True,
    leakage_found=False,
    hardcoding_found=False,
)


def make_settings(**values: float) -> Settings:
    try:
        return Settings(**values)
    except ValidationError as error:
        problem = error.errors()[0]
        raise MakotoError(f"{problem['loc'][0]}: {problem['msg']}") from None


def new_run(root: Path, paper: str, settings: Settings) -> tuple[RunStore, bool]:
    """Fetch the paper and create its run. Also says whether the paper had to be cut short."""
    load_config()  # checked before anything is downloaded
    loaded = load_paper(paper)
    store = RunStore.create(root, paper=loaded.source, text=loaded.text, settings=settings)
    return store, loaded.was_cut


def new_demo(root: Path) -> RunStore:
    return RunStore.create(root, paper=PAPER, text=PAPER_TEXT, settings=Settings(), demo=True)


def continue_run(
    store: RunStore, ask: Callable[[ApprovalRequest], Approval], notify: Callable[[str], None]
) -> None:
    """Work on a run in this process until it ends."""
    if store.info.demo:
        agents, runner = demo_agents(), DemoRunner()
    else:
        client = ModelClient(load_config(), record=store.log_event, notify=notify)
        agents, runner = real_agents(client), DockerRunner(store.run_id, notify)
    if not store.info.audited:
        agents = dataclasses.replace(agents, auditor=lambda request: NOT_AUDITED)
    run_workflow(store, agents, runner, ask=ask, notify=notify)


def continue_in_background(store: RunStore, answer: Approval | None = None) -> subprocess.Popen:
    """Work on a run in a process of its own, which goes on if the app is closed.

    It stops by itself at the approval step, unless `answer` is given for it.
    """
    command = [sys.executable, "-P", "-m", "makoto", "resume", store.run_id]
    with store.console_log.open("wb") as log:
        process = subprocess.Popen(
            command,
            cwd=store.root.resolve().parent,
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # so closing the terminal doesn't stop the run
        )
    try:
        with process.stdin as keyboard:
            keyboard.write(_typed(answer).encode())
    except BrokenPipeError:
        pass  # it ended early, and its log says why
    return process


def stop_run(store: RunStore) -> None:
    """Do what Ctrl+C does, whichever window the run was started from."""
    process = store.worker_pid()
    if process is None:
        raise MakotoError("This run can't be stopped from here. Use Ctrl+C where it was started.")
    os.kill(process, signal.SIGINT)


def _typed(answer: Approval | None) -> str:
    """An answer as it would be typed at the approval prompt."""
    if answer is None:
        return ""
    letter = next(letter for letter, decision in LETTERS.items() if decision is answer.decision)
    feedback = " ".join(answer.feedback.split())
    return f"{letter}\n{feedback}\n" if feedback else f"{letter}\n"
