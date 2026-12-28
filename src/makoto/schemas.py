"""Data contracts shared by the agents and the deterministic code (PRD section 7)."""

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Model(BaseModel):
    """Base for all contracts: unknown fields, NaN and infinity are rejected."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class MetricUnit(StrEnum):
    FRACTION = "fraction"
    PERCENT = "percent"
    RAW = "raw"


class ValueSource(StrEnum):
    STATED = "stated"
    ASSUMED = "assumed"


class RunMode(StrEnum):
    SMOKE = "smoke"
    FULL = "full"


class RunStatus(StrEnum):
    OK = "ok"
    ERROR = "error"
    TIMEOUT = "timeout"
    OUT_OF_MEMORY = "out_of_memory"
    INVALID_METRICS = "invalid_metrics"


class Severity(StrEnum):
    BLOCKER = "blocker"
    MINOR = "minor"


class Hyperparameter(Model):
    name: str
    value: str
    source: ValueSource


class EvaluationProtocol(Model):
    split: str
    preprocessing: str
    selection_rule: str


class MissingDetail(Model):
    detail: str
    assumption: str


class PublicSpec(Model):
    """The part of the spec the Engineer may see, once redacted."""

    title: str
    claim: str = Field(description="One sentence, without the target number.")
    task: str
    dataset: str
    method: str
    metric_name: str
    metric_unit: MetricUnit
    higher_is_better: bool
    hyperparameters: list[Hyperparameter]
    evaluation_protocol: EvaluationProtocol
    missing_details: list[MissingDetail]
    estimated_vram_gb: float = Field(ge=0)
    estimated_gpu_minutes: float = Field(ge=0)
    feasible: bool
    feasibility_reason: str


class HiddenSpec(Model):
    """The answer. Only the Reader, Auditor, user and verdict code may see it."""

    target_value: float
    tolerance: float = Field(gt=0, description="Absolute, in the metric's unit.")
    source_quote_location: str


class PaperSpec(Model):
    """Everything the Reader extracts. Never pass this to the Engineer or Lead."""

    public: PublicSpec
    hidden: HiddenSpec

    @model_validator(mode="after")
    def _fraction_target_in_range(self) -> Self:
        is_fraction = self.public.metric_unit is MetricUnit.FRACTION
        if is_fraction and not 0 <= self.hidden.target_value <= 1:
            raise ValueError("a fraction target must be between 0 and 1")
        return self


class ExperimentCode(Model):
    prepare_script: str
    experiment_script: str
    notes: str


class RunResult(Model):
    attempt: int = Field(ge=1)
    seed: int
    mode: RunMode
    status: RunStatus
    metric_value: float | None = None
    metric_unit: MetricUnit | None = None
    peak_vram_gb: float | None = Field(default=None, ge=0)
    duration_seconds: float = Field(ge=0)
    log_tail: str = ""

    @model_validator(mode="after")
    def _ok_means_measured(self) -> Self:
        measured = self.metric_value is not None and self.metric_unit is not None
        if self.status is RunStatus.OK and not measured:
            raise ValueError("a successful run needs a metric value and unit")
        if self.status is not RunStatus.OK and self.metric_value is not None:
            raise ValueError("a failed run must not carry a metric value")
        return self


class AuditIssue(Model):
    severity: Severity
    description: str
    evidence: str


class AuditReport(Model):
    passed: bool
    issues: list[AuditIssue]
    faithful_to_paper: bool
    leakage_found: bool
    hardcoding_found: bool

    @model_validator(mode="after")
    def _pass_is_consistent(self) -> Self:
        """An audit can't pass while reporting a problem that should fail it."""
        blocked = any(issue.severity is Severity.BLOCKER for issue in self.issues)
        if self.passed and (
            blocked or self.leakage_found or self.hardcoding_found or not self.faithful_to_paper
        ):
            raise ValueError("the audit is marked as passed but reports a blocking problem")
        return self
