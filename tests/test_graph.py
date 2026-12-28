import json
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from fakes import APPROVE, FAIL, PASS, REJECT, FakeRunner
from langsmith.utils import get_env_var, tracing_is_enabled

from makoto.agents import LeadDecision
from makoto.graph import Approval, Decision
from makoto.runner import PrepareResult
from makoto.schemas import RunStatus
from makoto.state import Settings
from makoto.store import StoreError
from makoto.verdict import FullRunStatus, Verdict


def full(attempt, *seeds):
    return [(attempt, "full", seed) for seed in seeds]


def events(lab, step):
    return [event for event in lab.store.events() if event["step"] == step]


# The seven scenarios in section 15 of the PRD


def test_straight_success(make_lab):
    lab = make_lab()
    lab.run()
    assert lab.report.outcome.verdict is Verdict.REPRODUCED
    assert lab.runner.ran == [(1, "smoke", 0), *full(1, 0, 1, 2)]
    assert lab.told["lead"] == []  # there was never more than one allowed action
    assert lab.store.status() == "reproduced"


def test_smoke_test_fails_once_then_succeeds(make_lab):
    lab = make_lab(runner=FakeRunner({(1, "smoke", 0): "error"}))
    lab.run()
    assert lab.report.outcome.verdict is Verdict.REPRODUCED
    assert lab.runner.ran == [(1, "smoke", 0), (2, "smoke", 0), *full(2, 0, 1, 2)]
    second = lab.told["engineer"][1]
    assert second.failures[0].status is RunStatus.ERROR
    assert second.previous_code.experiment_script == "train()  # version 1"


def test_audit_rejects_once_then_passes(make_lab):
    lab = make_lab(audits=[FAIL, PASS])
    lab.run()
    assert lab.report.outcome.verdict is Verdict.REPRODUCED
    assert lab.runner.ran[-3:] == full(2, 0, 1, 2)
    assert not lab.told["engineer"][1].audit.passed
    # The new attempt was judged on its own results only.
    assert {result.attempt for result in lab.told["auditor"][1].results} == {2}


def test_attempts_run_out(make_lab):
    failures = {(attempt, "smoke", 0): "error" for attempt in range(1, 5)}
    lab = make_lab(runner=FakeRunner(failures))
    lab.run()
    assert lab.report.outcome.verdict is Verdict.INCONCLUSIVE
    assert len(lab.told["engineer"]) == 4
    assert len(lab.told["lead"]) == 3  # no choice was left after the fourth


def test_user_rejects(make_lab):
    lab = make_lab(answers=[REJECT])
    lab.run()
    assert lab.store.status() == "rejected"
    assert lab.told["engineer"] == [] and lab.runner.ran == []
    assert not (lab.store.path / "report.json").exists()


def test_killed_between_seeds_then_resumed(make_lab):
    lab = make_lab()
    root, run_id = lab.store.root, lab.store.run_id
    script = Path(__file__).with_name("killed_run.py")
    process = subprocess.run(
        [sys.executable, script, root, run_id, lab.spec.model_dump_json()],
        capture_output=True,
        text=True,
    )
    assert process.returncode == -signal.SIGKILL, process.stderr
    assert lab.store.status() == "interrupted"

    lab.run()
    assert lab.runner.ran == full(1, 1, 2)  # seed 0 and the smoke test were not repeated
    assert all(told == [] for name, told in lab.told.items() if name != "auditor")
    assert lab.report.outcome.verdict is Verdict.REPRODUCED
    assert lab.report.outcome.seeds_successful == 3


def test_target_never_reaches_the_engineer_or_lead(make_lab, make_spec):
    leak = "beats 98.4%"
    issue = {"severity": "blocker", "description": leak, "evidence": "acc = 0.984"}
    audit = FAIL.model_validate({**FAIL.model_dump(), "issues": [issue]})
    lab = make_lab(
        spec=make_spec(
            title=leak,
            claim=leak,
            missing_details=[{"detail": leak, "assumption": leak}],
            feasibility_reason=leak,
        ),
        runner=FakeRunner({(1, "smoke", 0): "error", (2, "full", 1): "error"}),
        audits=[audit, PASS],
        lead=lambda briefing: LeadDecision(action="engineer", guidance=f"Make sure it {leak}"),
        answers=[Approval(decision=Decision.FEEDBACK, feedback=leak), APPROVE],
    )
    lab.run()
    assert len(lab.told["engineer"]) == 3 and len(lab.told["lead"]) == 2
    for briefing in lab.told["engineer"] + lab.told["lead"]:
        text = briefing.model_dump_json()
        assert "[hidden]" in text
        assert "98.4" not in text and "0.984" not in text
    assert lab.told["engineer"][1].guidance == "Make sure it beats [hidden]"
    assert "98.4" not in (lab.store.path / "spec.public.json").read_text()
    # The Reader and Auditor do need it.
    assert lab.told["reader"][1].feedback == leak
    assert lab.told["auditor"][0].spec.hidden.target_value == 98.4


# Approval


def test_feedback_goes_back_to_the_reader(make_lab):
    feedback = Approval(decision=Decision.FEEDBACK, feedback="Use Table 3")
    lab = make_lab(answers=[feedback, APPROVE])
    lab.run()
    assert [request.feedback for request in lab.told["reader"]] == ["", "Use Table 3"]
    assert lab.told["reader"][1].previous_spec == lab.spec
    assert len(lab.told["user"]) == 2


def test_approval_can_wait_for_another_day(make_lab):
    lab = make_lab()
    lab._ask = None  # closing the terminal at the prompt
    with pytest.raises(TypeError):
        lab.run()
    assert lab.store.status() == "waiting for approval"
    del lab._ask
    lab.run()
    assert len(lab.told["reader"]) == 1
    assert lab.report.outcome.verdict is Verdict.REPRODUCED


def test_running_a_finished_run_again_does_nothing(make_lab):
    lab = make_lab()
    lab.run()
    before = list(lab.runner.ran)
    lab.run()
    assert lab.runner.ran == before


# The Lead


def test_disallowed_action_is_replaced_and_logged(make_lab):
    lab = make_lab(
        runner=FakeRunner({(1, "smoke", 0): "error"}),
        lead=lambda briefing: LeadDecision(action="full_run"),
    )
    lab.run()
    assert len(lab.told["engineer"]) == 2
    (event,) = events(lab, "lead_overruled")
    assert (event["proposed"], event["used"]) == ("full_run", "engineer")


def test_lead_may_give_up_early(make_lab):
    lab = make_lab(
        runner=FakeRunner({(1, "smoke", 0): "error"}),
        lead=lambda briefing: LeadDecision(action="report"),
    )
    lab.run()
    assert len(lab.told["engineer"]) == 1
    assert lab.report.outcome.verdict is Verdict.INCONCLUSIVE


def test_audit_revisions_are_limited_separately_from_attempts(make_lab):
    lab = make_lab(audits=[FAIL] * 3, settings=Settings(max_attempts=10, max_audit_revisions=2))
    lab.run()
    assert len(lab.told["engineer"]) == 3
    assert lab.report.outcome.verdict is Verdict.INCONCLUSIVE


# Seeds and budget


def test_partially_successful_run_is_audited(make_lab):
    lab = make_lab(runner=FakeRunner({(1, "full", 2): "out_of_memory"}))
    lab.run()
    assert lab.report.outcome.verdict is Verdict.REPRODUCED
    assert lab.report.outcome.full_run_status is FullRunStatus.PARTIALLY_SUCCESSFUL


def test_one_successful_seed_goes_back_to_the_engineer(make_lab):
    lab = make_lab(runner=FakeRunner({(1, "full", 1): "error", (1, "full", 2): "timeout"}))
    lab.run()
    assert [failure.seed for failure in lab.told["engineer"][1].failures] == [1, 2]
    assert len(lab.told["auditor"]) == 1


@pytest.mark.parametrize(
    ("minutes", "seeds_run", "verdict"),
    [
        (4, 3, Verdict.REPRODUCED),  # exactly enough for the smoke test and three seeds
        (3, 2, Verdict.REPRODUCED),
        (2, 1, Verdict.INCONCLUSIVE),
        (1, 0, Verdict.INCONCLUSIVE),
    ],
)
def test_gpu_budget_runs_out(make_lab, minutes, seeds_run, verdict):
    lab = make_lab(settings=Settings(max_gpu_minutes=minutes))  # every run takes one minute
    lab.run()
    assert lab.runner.ran[1:] == full(1, *range(seeds_run))
    assert lab.report.outcome.verdict is verdict
    assert len(lab.told["auditor"]) == (1 if seeds_run >= 2 else 0)


def test_timeout_never_exceeds_the_remaining_budget(make_lab):
    timeouts = []
    runner = FakeRunner(before_run=lambda job: timeouts.append(job.timeout_seconds))
    make_lab(runner=runner, settings=Settings(max_gpu_minutes=10, run_timeout_minutes=8)).run()
    assert timeouts == [180, 480, 480, 420]


# Data


def test_unchanged_prepare_script_runs_once(make_lab):
    lab = make_lab(audits=[FAIL, PASS])
    lab.run()
    assert len(lab.runner.prepared) == 1


def test_failed_preparation_is_reported_and_tried_again(make_lab):
    failure = PrepareResult(RunStatus.ERROR, "download failed")
    lab = make_lab(runner=FakeRunner(prepare_results=[failure]))
    lab.run()
    assert "download failed" in lab.told["engineer"][1].failures[0].log_tail
    assert len(lab.runner.prepared) == 2
    assert lab.runner.ran[0] == (2, "smoke", 0)


# Safety


def test_a_run_cannot_be_worked_on_twice(make_lab):
    lab = make_lab()
    with lab.store.lock(), pytest.raises(StoreError, match="already active"):
        lab.run()


def test_tracing_stays_off(make_lab, monkeypatch):
    # A dead local address, so that nothing can be sent anywhere even if this test fails.
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "http://127.0.0.1:9")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    get_env_var.cache_clear()  # LangSmith remembers the environment it saw first
    try:
        assert tracing_is_enabled()
        seen = []
        make_lab(runner=FakeRunner(before_run=lambda job: seen.append(tracing_is_enabled()))).run()
    finally:
        get_env_var.cache_clear()
    assert seen and not any(seen)


def test_state_is_plain_json(make_lab, monkeypatch):
    from makoto import graph

    states = []
    original = graph.Workflow.report
    monkeypatch.setattr(
        graph.Workflow, "report", lambda self, state: states.append(state) or original(self, state)
    )
    make_lab().run()
    assert json.loads(json.dumps(states[0])) == states[0]


def test_failed_step_is_logged_and_can_be_retried(make_lab):
    lab = make_lab()
    audits, lab.audits = lab.audits, []
    with pytest.raises(IndexError):
        lab.run()
    assert events(lab, "auditor")[0]["error"] == "IndexError"
    lab.audits = audits
    lab.run()
    assert len(lab.runner.ran) == 4
    assert lab.report.outcome.verdict is Verdict.REPRODUCED
