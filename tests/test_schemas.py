import pytest
from pydantic import ValidationError

from makoto.schemas import HiddenSpec, PaperSpec, PublicSpec, RunResult


def test_public_and_hidden_specs_share_no_fields():
    assert not set(PublicSpec.model_fields) & set(HiddenSpec.model_fields)


def test_public_spec_rejects_hidden_fields(make_spec):
    data = make_spec().public.model_dump()
    with pytest.raises(ValidationError):
        PublicSpec.model_validate({**data, "target_value": 98.4})


def test_spec_survives_a_json_round_trip(make_spec):
    spec = make_spec()
    assert PaperSpec.model_validate(spec.model_dump(mode="json")) == spec


@pytest.mark.parametrize("target", [98.4, -0.1])
def test_fraction_target_must_be_in_range(make_spec, target):
    with pytest.raises(ValidationError):
        make_spec(target=target, unit="fraction")


@pytest.mark.parametrize("tolerance", [0, -1, float("nan"), float("inf")])
def test_tolerance_must_be_positive_and_finite(make_spec, tolerance):
    with pytest.raises(ValidationError):
        make_spec(tolerance=tolerance)


def test_successful_result_needs_a_value_and_failed_result_must_not_have_one():
    base = {"attempt": 1, "seed": 0, "mode": "full", "duration_seconds": 1}
    with pytest.raises(ValidationError):
        RunResult(**base, status="ok")
    with pytest.raises(ValidationError):
        RunResult(**base, status="ok", metric_value=1.0)
    with pytest.raises(ValidationError):
        RunResult(**base, status="error", metric_value=1.0, metric_unit="raw")


@pytest.mark.parametrize(
    "problem",
    [
        {"issues": [{"severity": "blocker", "description": "d", "evidence": "e"}]},
        {"leakage_found": True},
        {"hardcoding_found": True},
        {"faithful_to_paper": False},
    ],
)
def test_audit_cannot_pass_with_a_blocking_problem(make_audit, problem):
    with pytest.raises(ValidationError):
        make_audit(passed=True, **problem)
    assert not make_audit(passed=False, **problem).passed


def test_audit_can_pass_with_minor_issues(make_audit):
    assert make_audit(issues=[{"severity": "minor", "description": "d", "evidence": "e"}]).passed
