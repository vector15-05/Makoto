import pytest

from makoto.verdict import FullRunStatus, Verdict, decide_verdict, full_run_status

SEEDS = [0, 1, 2]


@pytest.fixture
def judge(make_spec, make_result, make_audit):
    """Judge a run from its per-seed values, where None is a failed seed."""

    def run(values, audit="passed", unit="percent", **spec):
        results = [
            make_result(seed, value, unit=unit)
            if value is not None
            else make_result(seed, status="error")
            for seed, value in enumerate(values)
        ]
        audits = {"passed": make_audit(), "failed": make_audit(passed=False), "none": None}
        return decide_verdict(
            make_spec(unit=unit, **spec), results, attempt=1, seeds=SEEDS, audit=audits[audit]
        )

    return run


# Target 98.4 and tolerance 0.5, so the limits are 0.5 and 1.5 away.
@pytest.mark.parametrize(
    ("shortfall", "verdict"),
    [
        (-1.0, Verdict.REPRODUCED),
        (0.0, Verdict.REPRODUCED),
        (0.5, Verdict.REPRODUCED),
        (0.51, Verdict.PARTLY_REPRODUCED),
        (1.5, Verdict.PARTLY_REPRODUCED),
        (1.51, Verdict.NOT_REPRODUCED),
    ],
)
@pytest.mark.parametrize("higher_is_better", [True, False])
def test_verdict_bands(judge, shortfall, verdict, higher_is_better):
    mean = 98.4 - shortfall if higher_is_better else 98.4 + shortfall
    outcome = judge([mean] * 3, higher_is_better=higher_is_better)
    assert outcome.verdict is verdict
    assert outcome.shortfall == pytest.approx(shortfall)


@pytest.mark.parametrize(
    ("target", "tolerance", "mean", "verdict"),
    [
        (0.984, 0.005, 0.979, Verdict.REPRODUCED),
        (0.984, 0.005, 0.969, Verdict.PARTLY_REPRODUCED),
        (0.984, 0.005, 0.9689, Verdict.NOT_REPRODUCED),
        (0.3, 0.1, 0.2, Verdict.REPRODUCED),
    ],
)
def test_boundaries_ignore_rounding_error(judge, target, tolerance, mean, verdict):
    outcome = judge([mean] * 3, unit="fraction", target=target, tolerance=tolerance)
    assert outcome.verdict is verdict


@pytest.mark.parametrize(
    ("values", "audit", "reason"),
    [
        ([None, None, None], "none", "No full run"),
        ([], "none", "No full run"),
        ([98.4, None, None], "none", "Fewer than 2"),
        ([98.4, None, None], "passed", "Fewer than 2"),
        ([98.4, 98.5, 98.3], "failed", "audit did not pass"),
        ([98.4, 98.5, 98.3], "none", "not audited"),
    ],
)
def test_inconclusive(judge, values, audit, reason):
    outcome = judge(values, audit=audit)
    assert outcome.verdict is Verdict.INCONCLUSIVE
    assert reason in outcome.reason


@pytest.mark.parametrize(
    ("values", "status"),
    [
        ([98.4, 98.5, 98.3], FullRunStatus.SUCCESSFUL),
        ([98.4, 98.5, None], FullRunStatus.PARTIALLY_SUCCESSFUL),
        ([98.4, None, None], FullRunStatus.PARTIALLY_SUCCESSFUL),
        ([None, None, None], FullRunStatus.FAILED),
        ([98.4, 98.5], FullRunStatus.PARTIALLY_SUCCESSFUL),  # stopped before the last seed
        ([], None),
    ],
)
def test_full_run_status(judge, values, status):
    assert judge(values).full_run_status is status


def test_impossible_seed_counts_are_rejected():
    for successful, requested in [(4, 3), (-1, 3), (0, 0)]:
        with pytest.raises(ValueError):
            full_run_status(successful, requested)


def test_mean_and_deviation_use_successful_seeds_only(judge):
    outcome = judge([98.0, None, 99.0])
    assert outcome.verdict is Verdict.REPRODUCED
    assert outcome.mean == pytest.approx(98.5)
    assert outcome.standard_deviation == pytest.approx(0.7071, abs=1e-4)
    assert outcome.seeds_successful == 2


@pytest.mark.parametrize("higher_is_better", [True, False])
@pytest.mark.parametrize(("better_by", "warned"), [(1.5, False), (1.51, True)])
def test_warning_when_far_better_than_target(judge, higher_is_better, better_by, warned):
    centre = 50 + better_by if higher_is_better else 50 - better_by
    values = [centre - 0.1, centre, centre + 0.1]
    outcome = judge(values, target=50, higher_is_better=higher_is_better)
    assert outcome.verdict is Verdict.REPRODUCED
    assert any("beats the target" in warning for warning in outcome.warnings) is warned


def test_warning_when_every_seed_is_identical(judge):
    assert any("exactly the same" in w for w in judge([98.4, 98.4, 98.4]).warnings)
    assert not judge([98.4, 98.4, 98.5]).warnings
    assert not judge([98.4, None, None]).warnings


def test_other_attempts_and_smoke_runs_are_ignored(make_spec, make_result, make_audit):
    results = [
        make_result(0, 10.0, attempt=1),
        make_result(0, 10.0, attempt=2, mode="smoke"),
        make_result(0, 98.4, attempt=2),
        make_result(1, 98.5, attempt=2),
    ]
    outcome = decide_verdict(make_spec(), results, attempt=2, seeds=[0, 1], audit=make_audit())
    assert outcome.verdict is Verdict.REPRODUCED
    assert outcome.mean == pytest.approx(98.45)


def test_repeated_seeds_and_wrong_units_are_errors(make_spec, make_result, make_audit):
    for results in (
        [make_result(0), make_result(0)],
        [make_result(7)],
        [make_result(0, 0.984, unit="fraction")],
    ):
        with pytest.raises(ValueError):
            decide_verdict(make_spec(), results, attempt=1, seeds=SEEDS, audit=make_audit())
