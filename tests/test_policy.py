import pytest

from makoto.policy import Action, Progress, allowed_actions

ENGINEER, FULL_RUN, AUDITOR, REPORT = Action

SMOKE_FAILED = {"has_code": True, "smoke_passed": False}
SMOKE_PASSED = {"has_code": True, "smoke_passed": True}
NO_SEEDS = {**SMOKE_PASSED, "successful_seeds": 0}
ONE_SEED = {**SMOKE_PASSED, "successful_seeds": 1}
TWO_SEEDS = {**SMOKE_PASSED, "successful_seeds": 2}
ALL_SEEDS = {**SMOKE_PASSED, "successful_seeds": 3}
AUDIT_FAILED = {**ALL_SEEDS, "audit_passed": False}
AUDIT_PASSED = {**ALL_SEEDS, "audit_passed": True}
NO_ATTEMPTS = {"attempts_used": 4}
NO_REVISIONS = {"audit_revisions_used": 2}


def actions(state, **limits):
    fields = {"max_attempts": 4, "max_audit_revisions": 2, "attempts_used": 1, **state, **limits}
    return allowed_actions(Progress(**fields))


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        pytest.param({"attempts_used": 0}, (ENGINEER,), id="no code yet"),
        pytest.param(SMOKE_FAILED, (ENGINEER, REPORT), id="smoke failed"),
        pytest.param(SMOKE_FAILED | NO_ATTEMPTS, (REPORT,), id="smoke failed, no attempts"),
        pytest.param(SMOKE_PASSED, (FULL_RUN,), id="smoke passed"),
        pytest.param(SMOKE_PASSED | NO_ATTEMPTS, (FULL_RUN,), id="smoke passed on last attempt"),
        pytest.param(NO_SEEDS, (ENGINEER, REPORT), id="full run failed"),
        pytest.param(NO_SEEDS | NO_ATTEMPTS, (REPORT,), id="full run failed, no attempts"),
        pytest.param(ONE_SEED, (ENGINEER, REPORT), id="one seed"),
        pytest.param(ONE_SEED | NO_ATTEMPTS, (REPORT,), id="one seed, no attempts"),
        pytest.param(TWO_SEEDS, (AUDITOR,), id="partially successful"),
        pytest.param(ALL_SEEDS, (AUDITOR,), id="successful"),
        pytest.param(ALL_SEEDS | NO_ATTEMPTS, (AUDITOR,), id="successful on last attempt"),
        pytest.param(AUDIT_FAILED, (ENGINEER, REPORT), id="audit failed"),
        pytest.param(AUDIT_FAILED | NO_REVISIONS, (REPORT,), id="audit failed, no revisions"),
        pytest.param(AUDIT_FAILED | NO_ATTEMPTS, (REPORT,), id="audit failed, no attempts"),
        pytest.param(AUDIT_PASSED, (REPORT,), id="audit passed"),
        pytest.param(NO_ATTEMPTS, (REPORT,), id="engineer never returned code"),
    ],
)
def test_allowed_actions(state, expected):
    assert actions(state) == expected


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ({}, (REPORT,)),
        (SMOKE_FAILED, (REPORT,)),
        (SMOKE_PASSED, (REPORT,)),
        (NO_SEEDS, (REPORT,)),
        (ONE_SEED, (REPORT,)),
        (TWO_SEEDS, (AUDITOR,)),
        (ALL_SEEDS, (AUDITOR,)),
        (AUDIT_FAILED, (REPORT,)),
        (AUDIT_PASSED, (REPORT,)),
    ],
)
def test_exhausted_budget_takes_priority(state, expected):
    assert actions(state, gpu_budget_exhausted=True) == expected


@pytest.mark.parametrize(
    "state",
    [
        {"smoke_passed": True},
        {**SMOKE_FAILED, "successful_seeds": 3},
        {"has_code": True, "successful_seeds": 3},
        {**ONE_SEED, "audit_passed": True},
        {**SMOKE_PASSED, "audit_passed": False},
    ],
)
def test_results_left_over_from_an_older_attempt_are_rejected(state):
    with pytest.raises(ValueError):
        actions(state)


def test_untested_code_is_an_error():
    with pytest.raises(ValueError):
        actions({"has_code": True})
