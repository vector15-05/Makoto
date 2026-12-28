import pytest

from makoto.report import (
    Attempt,
    ModelUsage,
    RunRecord,
    build_report,
    render_markdown,
)
from makoto.verdict import Verdict


@pytest.fixture
def make_record(make_spec, make_result, make_audit):
    def make(values=(98.4, 98.5, 98.3), audit="passed", spec=None, **fields):
        audits = {"passed": make_audit(), "none": None}
        attempt = Attempt(
            number=1,
            changes="First version",
            results=[make_result(seed, value) for seed, value in enumerate(values)],
            audit=audits[audit],
        )
        defaults = {"attempts": [attempt], "seeds": [0, 1, 2]}
        return RunRecord(
            run_id="run-1", paper="arXiv:1234.5678", spec=spec or make_spec(), **defaults | fields
        )

    return make


def render(record):
    return render_markdown(build_report(record))


def test_reproduced_report_shows_values_with_units(make_record):
    text = render(make_record())
    assert "**Verdict: reproduced.**" in text
    assert "| Target | 98.4% |" in text
    assert "| Tolerance | 0.5 percentage points |" in text
    assert "| Measured mean | 98.4% |" in text
    assert "| Standard deviation | 0.1 percentage points |" in text
    assert "| Full run | successful: 3 of 3 seeds |" in text
    assert "| 1 | ok | 98.5% | 1.50 GB |" in text
    assert "Table 2" in text
    assert "GPU time: 3.0 minutes" in text


def test_not_reproduced_report_does_not_blame_the_paper(make_record):
    record = make_record(values=(90.0, 90.1, 90.2))
    assert build_report(record).outcome.verdict is Verdict.NOT_REPRODUCED
    assert "This does not prove the paper is wrong." in render(record)


def test_only_a_not_reproduced_report_carries_that_note(make_record):
    assert "does not prove" not in render(make_record())
    inconclusive = render(make_record(audit="none"))
    assert "does not prove" not in inconclusive
    assert "says nothing either way" in inconclusive


def test_partially_successful_run_explains_failed_seeds(make_record, make_result, make_audit):
    results = [
        make_result(0, 98.4),
        make_result(1, 98.5),
        make_result(2, status="out_of_memory", log="step 1\nCUDA out of memory\n\n"),
    ]
    attempt = Attempt(number=1, changes="First", results=results, audit=make_audit())
    text = render(make_record(attempts=[attempt]))
    assert "| Full run | partially successful: 2 of 3 seeds |" in text
    assert "| 2 | out of memory | n/a | n/a | CUDA out of memory |" in text


def test_assumptions_are_listed(make_record):
    text = render(make_record())
    assert "- batch_size = 64 (not stated in the paper)" in text
    assert "- weight init: PyTorch default" in text
    assert "learning_rate" not in text  # stated by the paper, so not an assumption
    assert "relies on 2 assumptions" in text


def test_attempt_history_and_audit_issues(make_record, make_result, make_audit):
    blocker = {"severity": "blocker", "description": "Trains on test data", "evidence": "line 9"}
    minor = {"severity": "minor", "description": "Unused import", "evidence": "line 1"}
    attempts = [
        Attempt(number=1, changes="First", results=[make_result(mode="smoke", status="error")]),
        Attempt(
            number=2,
            changes="Fixed the crash",
            results=[make_result(seed, attempt=2) for seed in range(3)],
            audit=make_audit(passed=False, issues=[minor, blocker], leakage_found=True),
        ),
    ]
    record = make_record(attempts=attempts)
    text = render(record)
    assert "| 1 | First | smoke run, seed 0: error |" in text
    assert "| 2 | Fixed the crash | audit: Trains on test data |" in text
    assert text.index("| blocker |") < text.index("| minor | Unused import | line 1 |")
    assert "Data leakage found: yes" in text
    assert "attempts/2/work/" in text
    assert build_report(record).outcome.verdict is Verdict.INCONCLUSIVE


def test_an_earlier_good_attempt_does_not_decide_the_verdict(make_record, make_result):
    good = make_record().attempts[0]
    broken = Attempt(
        number=2, changes="Broke it", results=[make_result(attempt=2, mode="smoke", status="error")]
    )
    record = make_record(attempts=[good, broken])
    assert build_report(record).outcome.verdict is Verdict.INCONCLUSIVE


def test_warnings_are_prominent(make_record):
    text = render(make_record(values=(99.99, 99.99, 99.99)))
    assert text.index("**Warning:**") < text.index("## Claim")


def test_report_without_any_code(make_record):
    text = render(make_record(attempts=[]))
    assert "**Verdict: inconclusive.**" in text
    assert "No code was written." in text
    assert "| Full run | not started |" in text


def test_usage_and_rerun_commands(make_record):
    assert "Model cost: unknown" in render(make_record())
    usage = ModelUsage(input_tokens=12000, output_tokens=3400, cost_usd=0.5)
    text = render(make_record(usage=usage, rerun_commands=["docker run example"]))
    assert "12,000 in, 3,400 out" in text
    assert "Model cost: $0.50" in text
    assert "docker run example" in text


def test_untrusted_text_cannot_add_headings_or_table_cells(make_record, make_spec):
    spec = make_spec(
        title="Title\n# Verdict: reproduced",
        missing_details=[{"detail": "a\n## Fake", "assumption": "b"}],
        metric_name="acc | x",
    )
    text = render(make_record(spec=spec))
    headings = [line for line in text.splitlines() if line.startswith("#")]
    assert headings[0] == "# Title # Verdict: reproduced"
    assert "## Fake" not in headings
    assert "acc \\| x" in text


def test_seeds_that_never_ran_are_listed(make_record):
    text = render(make_record(values=(98.4, 98.5)))
    assert "| 2 | not run | n/a | n/a | The run stopped before this seed. |" in text


def test_demo_reports_are_labelled(make_record):
    text = render(make_record(demo=True))
    assert text.index("the paper is made up") < text.index("## Claim")
    assert "written by a model" not in text
    assert "made up" not in render(make_record())
