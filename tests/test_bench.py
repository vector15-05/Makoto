import json
from dataclasses import replace

import pytest
import yaml
from fakes import FAIL, PASS, FakeRunner

from makoto import launch
from makoto.bench import (
    Approver,
    Bench,
    BenchError,
    Case,
    CaseResult,
    altered,
    load_cases,
    render_summary,
    unaudited_verdict,
)
from makoto.demo import PAPER_TEXT, DemoRunner, demo_agents
from makoto.graph import ApprovalRequest, Decision, run_workflow
from makoto.models import ModelCallError
from makoto.paper import Paper
from makoto.state import Settings
from makoto.verdict import Verdict

CASE = {
    "name": "demo",
    "paper": "paper.txt",
    "claim": "Table 1, logistic regression.",
    "target": 93.1,
    "tolerance": 1.0,
    "metric_unit": "percent",
    "expected": "reproduced",
    "checked": "by hand",
}


@pytest.fixture
def make_bench(tmp_path):
    def make(*cases, **options):
        path = tmp_path / "set.yaml"
        path.write_text(yaml.safe_dump({"papers": [{**CASE, **case} for case in cases]}))
        return Bench(tmp_path / "runs", path, **options)

    return make


def load(source):
    return Paper("a paper", PAPER_TEXT)


def work(store, ask, notify):
    run_workflow(store, demo_agents(), DemoRunner(), ask=ask, notify=notify)


def test_a_benchmark_from_start_to_summary(make_bench):
    bench = make_bench({}, {"name": "wrong-claim", "target": 50.0})
    said = []
    bench.run(said.append, load, work)
    good, wrong = bench.results()
    assert good.verdict is good.unaudited_verdict is Verdict.REPRODUCED
    assert good.attempts == 2 and good.mean.endswith("%")
    # The demo's Reader ignores feedback, so the right claim is never found.
    assert wrong.verdict is None
    decisions = [e["decision"] for e in bench.find(wrong.case).events() if "decision" in e]
    assert decisions == ["feedback", "feedback", "reject"]

    text = bench.write_summary().read_text()
    assert "| Correct verdicts | 1 of 2 | 1 of 2 |" in text
    assert "| Completed (not inconclusive) | 1 of 2 | 1 of 2 |" in text
    assert "| False reproductions | 0 of 2 | 0 of 2 |" in text


def test_it_continues_where_it_stopped(make_bench):
    calls = []

    def limited(store, ask, notify):
        calls.append(store.run_id)
        if len(calls) == 2:
            raise ModelCallError("daily limit")
        work(store, ask, notify)

    bench = make_bench({}, {"name": "second"})
    with pytest.raises(ModelCallError):
        bench.run(print, load, limited)
    assert len(bench.results()) == 1
    make_bench({}, {"name": "second"}).run(print, load, limited)
    assert len(calls) == 3 and calls[1] == calls[2]  # the same run went on
    assert len(bench.results()) == 2
    bench.run(print, load, limited)
    assert len(calls) == 3  # nothing is left to do


def test_a_changed_case_gets_a_new_run(make_bench):
    bench = make_bench({})
    bench.run(print, load, work)
    assert make_bench({"tolerance": 0.5}).results() == []


def test_altered_papers_are_labelled(make_bench):
    bench = make_bench({"edits": [{"find": PAPER_TEXT[:40], "replace": "CHANGED"}]})
    bench.run(print, load, work)
    store = bench.find(bench.cases[0])
    assert store.paper_text.startswith("CHANGED")
    assert "altered for the benchmark" in store.read_report()


@pytest.mark.parametrize("text", ["no match", "0.87 and 0.87"])
def test_an_edit_must_fit_exactly_once(text):
    case = Case.model_validate({**CASE, "edits": [{"find": "0.87", "replace": "0.37"}]})
    with pytest.raises(BenchError):
        altered(case, text)
    assert altered(case, "error 0.87%") == "error 0.37%"


def test_the_auditor_can_be_turned_off(make_bench, monkeypatch):
    def never(request):
        raise AssertionError("the Auditor was asked")

    agents = replace(demo_agents(), auditor=never)
    monkeypatch.setattr(launch, "real_agents", lambda client: agents)
    monkeypatch.setattr(launch, "ModelClient", lambda *args, **options: None)
    monkeypatch.setattr(launch, "load_config", lambda: None)
    monkeypatch.setattr(launch, "DockerRunner", lambda run_id, notify: DemoRunner())
    with pytest.raises(AssertionError):
        make_bench({}).run(print, load)
    bench = make_bench({}, audited=False)
    bench.run(print, load)
    report = bench.find(bench.cases[0]).read_report()
    assert "Auditor was turned off" in report and "(Auditor turned off)" in report
    assert "without the Auditor" in bench.write_summary().read_text()
    assert bench.name == "set-no-auditor"  # kept apart from the audited results


@pytest.mark.parametrize(
    ("change", "approved"),
    [
        ({}, True),
        ({"target": 98.5}, False),
        ({"tolerance": 0.4}, False),
        ({"unit": "raw"}, False),
        ({"higher_is_better": False}, False),
        ({"method": "anything else"}, True),  # judged by the Auditor, not corrected here
    ],
)
def test_only_the_intended_claim_is_approved(make_spec, make_lab, change, approved):
    case = Case.model_validate({**CASE, "target": 98.4, "tolerance": 0.5})
    store = make_lab().store
    request = ApprovalRequest(
        spec=make_spec(**change), settings=Settings(), vram_budget_gb=3, warnings=[]
    )
    answer = Approver(case, store)(request)
    assert answer.decision is (Decision.APPROVE if approved else Decision.FEEDBACK)
    if not approved:
        assert case.claim in answer.feedback and "98.4%" in answer.feedback


def test_what_would_have_been_reported_without_an_audit(make_lab):
    # Attempt 1 cheats its way to the target. The Auditor sees it, and attempt 2 is honest.
    honest = {(2, "full", seed): 60.0 + seed for seed in range(3)}
    lab = make_lab(runner=FakeRunner(honest), audits=[FAIL, PASS])
    lab.run()
    assert lab.report.outcome.verdict is Verdict.NOT_REPRODUCED
    assert unaudited_verdict(lab.report) is Verdict.REPRODUCED

    lab = make_lab(runner=FakeRunner({(1, "smoke", 0): "error"}), settings=Settings(max_attempts=1))
    lab.run()
    assert unaudited_verdict(lab.report) is Verdict.INCONCLUSIVE


def test_summary_counts():
    true = Case.model_validate(CASE)
    false = Case.model_validate({**CASE, "name": "false", "expected": "not_reproduced"})

    def result(case, verdict, unaudited):
        return CaseResult(case, "id", verdict, unaudited, "1%", 2, 10, 1000)

    text = render_summary(
        [true, false],
        [
            result(true, Verdict.INCONCLUSIVE, Verdict.REPRODUCED),
            result(false, Verdict.NOT_REPRODUCED, Verdict.REPRODUCED),
        ],
        True,
    )
    assert "| Correct verdicts | 1 of 2 | 1 of 2 |" in text
    assert "| Completed (not inconclusive) | 1 of 2 | 2 of 2 |" in text
    assert "| False reproductions | 0 of 2 | 1 of 2 |" in text


@pytest.mark.parametrize(
    "content",
    [
        "",
        "papers: []",
        "papers: 3",
        "nonsense: [",
        yaml.safe_dump({"papers": [CASE, CASE]}),
        yaml.safe_dump({"papers": [{**CASE, "name": "../x"}]}),
        yaml.safe_dump({"papers": [{**CASE, "extra": 1}]}),
        yaml.safe_dump({"papers": [{**CASE, "expected": "maybe"}]}),
    ],
)
def test_bad_files_are_explained(tmp_path, content):
    path = tmp_path / "set.yaml"
    path.write_text(content)
    with pytest.raises(BenchError, match=r"set\.yaml"):
        load_cases(path)


def test_the_index_is_plain_json(make_bench, tmp_path):
    bench = make_bench({})
    bench.run(print, load, work)
    index = json.loads((tmp_path / "runs/bench/set.json").read_text())
    assert index["demo"]["run_id"] == bench.find(bench.cases[0]).run_id
