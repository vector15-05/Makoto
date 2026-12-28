"""The agents that use a model. Each one turns its request into a prompt and checks the answer."""

import json
import secrets
from importlib.resources import files
from typing import Any

from pydantic import BaseModel

from makoto import sandbox
from makoto.agents import (
    Agents,
    AuditRequest,
    EngineerBriefing,
    LeadBriefing,
    LeadDecision,
    ReaderRequest,
    RunFailure,
)
from makoto.models import ModelClient
from makoto.schemas import AuditReport, ExperimentCode, PaperSpec


def real_agents(client: ModelClient) -> Agents:
    def reader(request: ReaderRequest) -> PaperSpec:
        return client.ask("reader", _prompt("reader"), reader_request(request), PaperSpec)

    def engineer(briefing: EngineerBriefing) -> ExperimentCode:
        request = engineer_request(briefing)
        return client.ask("engineer", _prompt("engineer"), request, ExperimentCode)

    def auditor(request: AuditRequest) -> AuditReport:
        return client.ask("auditor", _prompt("auditor"), auditor_request(request), AuditReport)

    def lead(briefing: LeadBriefing) -> LeadDecision:
        return client.ask("lead", _prompt("lead"), lead_request(briefing), LeadDecision)

    return Agents(reader=reader, engineer=engineer, auditor=auditor, lead=lead)


def reader_request(request: ReaderRequest) -> str:
    parts = [_limits(request.vram_budget_gb, request.minutes_per_seed)]
    if request.previous_spec:
        parts += [
            _section("Your earlier specification", _json(request.previous_spec)),
            _section("Feedback from the user", request.feedback),
        ]
    parts.append(_untrusted("The paper", request.paper_text))
    return "\n\n".join(parts)


def engineer_request(briefing: EngineerBriefing) -> str:
    parts = [
        _section("Specification", _json(briefing.spec)),
        _limits(briefing.vram_budget_gb, briefing.minutes_per_seed),
        _section("Available packages (Python 3.12)", ", ".join(sandbox.main_packages())),
    ]
    if code := briefing.previous_code:
        parts += [
            _section(f"This is attempt {briefing.attempt}. Your earlier notes", code.notes),
            _section("Your earlier prepare.py", code.prepare_script),
            _section("Your earlier experiment.py", code.experiment_script),
        ]
    if briefing.guidance:
        parts.append(_section("Guidance from the Lead", briefing.guidance))
    parts += _problems(briefing.failures, briefing.audit)
    return "\n\n".join(parts)


def auditor_request(request: AuditRequest) -> str:
    flagged = "\n".join(match.code for match in request.target_literals) or "none"
    results = "\n".join(
        f"{result.mode} run, seed {result.seed}: {result.status}, "
        f"value {result.metric_value}, {result.duration_seconds:.0f} seconds"
        for result in request.results
    )
    return "\n\n".join(
        [
            _section("Specification, including the target", _json(request.spec)),
            _section("Results", results),
            _untrusted("The paper", request.paper_text),
            _untrusted("prepare.py", request.code.prepare_script),
            _untrusted("experiment.py", request.code.experiment_script),
            _untrusted("The Engineer's notes", request.code.notes),
            _untrusted("Lines containing the target number", flagged),
        ]
    )


def lead_request(briefing: LeadBriefing) -> str:
    return "\n\n".join(
        [
            _section("Allowed actions", ", ".join(briefing.allowed_actions)),
            _section("Attempts", f"{briefing.attempts_used} of {briefing.max_attempts} used"),
            _section("Specification", _json(briefing.spec)),
            *_problems(briefing.failures, briefing.audit),
        ]
    )


def _problems(failures: list[RunFailure], audit: AuditReport | None) -> list[str]:
    parts = []
    for failure in failures:
        title = f"Log of the failed {failure.mode} run, seed {failure.seed}: {failure.status}"
        parts.append(_untrusted(title, failure.log_tail))
    if audit:
        parts.append(_untrusted("Audit report", _json(audit)))
    return parts


def _limits(vram_budget_gb: float | None, minutes_per_seed: float) -> str:
    memory = "none" if vram_budget_gb is None else f"{vram_budget_gb:g} GB"
    return _section(
        "Limits", f"GPU memory: {memory}\nTime for one full run: {minutes_per_seed:.0f} minutes"
    )


def _section(title: str, text: str) -> str:
    return f"## {title}\n{text}"


def _untrusted(title: str, text: str) -> str:
    """Mark text as data. The random tag can't be closed by the text itself."""
    tag = f"untrusted-{secrets.token_hex(4)}"
    return f"## {title}\n<{tag}>\n{text}\n</{tag}>"


def _json(model: BaseModel) -> str:
    data: dict[str, Any] = model.model_dump(mode="json")
    return json.dumps(data, indent=2, ensure_ascii=False)


def _prompt(agent: str) -> str:
    return (files("makoto") / "prompts" / f"{agent}.md").read_text(encoding="utf-8")
