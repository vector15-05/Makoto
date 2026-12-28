"""What each agent is given and must return.

An agent is a function from its request to its answer. That keeps the graph independent of
models: tests and the demo use plain functions, and `agents.real` uses a model.
"""

from collections.abc import Callable
from dataclasses import dataclass

from makoto.policy import Action
from makoto.redact import LiteralMatch
from makoto.schemas import (
    AuditReport,
    ExperimentCode,
    Model,
    PaperSpec,
    PublicSpec,
    RunMode,
    RunResult,
    RunStatus,
)


class ReaderRequest(Model):
    paper_text: str
    vram_budget_gb: float | None
    minutes_per_seed: float
    feedback: str = ""
    previous_spec: PaperSpec | None = None


class RunFailure(Model):
    mode: RunMode
    seed: int
    status: RunStatus
    peak_vram_gb: float | None
    log_tail: str


class EngineerBriefing(Model):
    """Everything the Engineer is told. Built only by `agents.briefing`, which hides the target."""

    spec: PublicSpec
    attempt: int
    vram_budget_gb: float | None
    minutes_per_seed: float
    guidance: str
    previous_code: ExperimentCode | None
    failures: list[RunFailure]
    audit: AuditReport | None


class LeadBriefing(Model):
    """Everything the Lead is told. Built only by `agents.briefing`, which hides the target."""

    spec: PublicSpec
    allowed_actions: list[Action]
    attempts_used: int
    max_attempts: int
    failures: list[RunFailure]
    audit: AuditReport | None


class LeadDecision(Model):
    action: str  # not `Action`: a model may answer anything, and the graph checks it
    guidance: str = ""


class AuditRequest(Model):
    paper_text: str
    spec: PaperSpec
    code: ExperimentCode
    results: list[RunResult]
    target_literals: list[LiteralMatch]


@dataclass(frozen=True)
class Agents:
    reader: Callable[[ReaderRequest], PaperSpec]
    engineer: Callable[[EngineerBriefing], ExperimentCode]
    auditor: Callable[[AuditRequest], AuditReport]
    lead: Callable[[LeadBriefing], LeadDecision]
