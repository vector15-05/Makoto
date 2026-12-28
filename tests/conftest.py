"""Builders for valid test data. Each test overrides only what it is about."""

import pytest
from fakes import Lab

from makoto.schemas import (
    AuditReport,
    HiddenSpec,
    MetricUnit,
    PaperSpec,
    PublicSpec,
    RunMode,
    RunResult,
    RunStatus,
)
from makoto.state import Settings
from makoto.store import RunStore


@pytest.fixture
def make_spec():
    def make(target=98.4, tolerance=0.5, unit="percent", higher_is_better=True, **public):
        fields = {
            "title": "A Small CNN",
            "claim": "A small CNN classifies MNIST digits accurately.",
            "task": "image classification",
            "dataset": "MNIST",
            "method": "a small CNN",
            "metric_name": "test_accuracy",
            "metric_unit": unit,
            "higher_is_better": higher_is_better,
            "hyperparameters": [
                {"name": "learning_rate", "value": "0.001", "source": "stated"},
                {"name": "batch_size", "value": "64", "source": "assumed"},
            ],
            "evaluation_protocol": {
                "split": "official test split",
                "preprocessing": "scale to 0-1",
                "selection_rule": "last epoch",
            },
            "missing_details": [{"detail": "weight init", "assumption": "PyTorch default"}],
            "estimated_vram_gb": 1.0,
            "estimated_gpu_minutes": 10.0,
            "feasible": True,
            "feasibility_reason": "small model",
        }
        return PaperSpec(
            public=PublicSpec.model_validate({**fields, **public}),
            hidden=HiddenSpec(
                target_value=target, tolerance=tolerance, source_quote_location="Table 2"
            ),
        )

    return make


@pytest.fixture
def make_result():
    def make(seed=0, value=98.4, status="ok", unit="percent", attempt=1, mode="full", log=""):
        ok = status == "ok"
        return RunResult(
            attempt=attempt,
            seed=seed,
            mode=RunMode(mode),
            status=RunStatus(status),
            metric_value=value if ok else None,
            metric_unit=MetricUnit(unit) if ok else None,
            peak_vram_gb=1.5 if ok else None,
            duration_seconds=60,
            log_tail=log,
        )

    return make


@pytest.fixture
def make_audit():
    def make(passed=True, issues=(), **fields):
        defaults = {"faithful_to_paper": True, "leakage_found": False, "hardcoding_found": False}
        return AuditReport.model_validate(
            {"passed": passed, "issues": list(issues), **defaults, **fields}
        )

    return make


@pytest.fixture
def make_lab(tmp_path, make_spec):
    def make(spec=None, settings=None, **options):
        store = RunStore.create(
            tmp_path / "runs", paper="paper", text="the paper", settings=settings or Settings()
        )
        return Lab(store, spec or make_spec(), **options)

    return make
