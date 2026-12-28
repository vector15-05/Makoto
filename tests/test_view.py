import os
import subprocess
import sys
import time

import pytest
from fakes import APPROVE, FAIL, PASS, REJECT, FakeRunner

from makoto import launch
from makoto.errors import MakotoError
from makoto.graph import Approval, Decision, pending_approval
from makoto.state import Settings
from makoto.store import RunStore, StoreError
from makoto.view import duration, next_step, printable, view_run


def marks(view):
    return {name: str(mark) for name, mark in view.stages.items()}


def texts(view):
    return [line.text for line in view.lines]


@pytest.mark.parametrize(
    ("last", "expected"),
    [
        ([], "reader"),
        ([{"step": "started"}], "reader"),
        ([{"step": "reader"}], "approval"),
        ([{"step": "approval", "decision": "feedback"}], "reader"),
        ([{"step": "approval", "decision": "reject"}], None),
        ([{"step": "approval", "decision": "approve"}], "lead"),
        ([{"step": "lead", "action": "auditor"}], "auditor"),
        ([{"step": "engineer"}], "smoke_test"),
        ([{"step": "smoke_test"}, {"step": "model_call"}], "lead"),
        ([{"step": "lead", "action": "full_run"}, {"step": "seed"}], "full_run"),
        ([{"step": "lead", "action": "engineer"}, {"step": "engineer", "error": "X"}], "engineer"),
        ([{"step": "report"}], None),
    ],
)
def test_next_step(last, expected):
    assert next_step(last) == expected


def test_a_finished_run(make_lab):
    lab = make_lab()
    lab.run()
    view = view_run(lab.store)
    assert view.status == "reproduced" and view.step is None
    assert set(marks(view).values()) == {"done"}
    assert view.values == pytest.approx([98.4, 98.5, 98.6]) and view.mean == pytest.approx(98.5)
    assert view.gpu_seconds == 4 * 60
    assert view.vram_budget_gb == 3.1
    assert "Seed 1 finished: 98.5% (1m 00s)" in texts(view)
    assert texts(view)[0] == "Run started" and texts(view)[-1] == "Report written"


def test_a_new_attempt_starts_its_stages_again(make_lab):
    seen = []
    lab = make_lab(audits=[FAIL, PASS])
    engineer = lab._engineer
    lab._engineer = lambda briefing: seen.append(view_run(lab.store)) or engineer(briefing)
    lab.run()
    first, second = seen
    assert first.attempt == 1 and first.running and marks(first)["engineer"] == "active"
    assert second.attempt == 2 and second.values == []  # attempt 1's seeds don't count
    assert marks(second)["engineer"] == "active"
    assert {marks(second)[step] for step in ("smoke_test", "full_run", "auditor")} == {"todo"}
    final = view_run(lab.store)
    assert marks(final)["auditor"] == "done"
    audits = [line for line in final.lines if line.text.startswith("Auditor")]
    assert [line.good for line in audits] == [False, True]


def test_failed_and_partial_steps_are_marked(make_lab):
    runner = FakeRunner({(1, "smoke", 0): "error", (2, "full", 1): "timeout"})
    lab = make_lab(runner=runner)
    lab.run()
    view = view_run(lab.store)
    assert marks(view)["full_run"] == "partial"
    assert [str(seed.mark) for seed in view.seeds] == ["done", "failed", "done"]
    assert "Smoke test of attempt 1 failed: error (0s)" in texts(view)
    assert "Seed 1 failed: timeout (1m 00s)" in texts(view)

    lab = make_lab(runner=FakeRunner({(1, "smoke", 0): "error"}), settings=Settings(max_attempts=1))
    lab.run()
    assert marks(view_run(lab.store))["smoke_test"] == "failed"
    assert marks(view_run(lab.store))["full_run"] == "todo"


def test_a_running_seed(make_lab):
    seen = []
    runner = FakeRunner(before_run=lambda job: seen.append(view_run(lab.store)))
    lab = make_lab(runner=runner)
    lab.run()
    assert marks(seen[0])["smoke_test"] == "active"
    assert [str(seed.mark) for seed in seen[2].seeds] == ["done", "active", "todo"]


def test_a_rejected_run(make_lab):
    lab = make_lab(answers=[REJECT])
    lab.run()
    view = view_run(lab.store)
    assert view.status == "rejected" and view.step is None
    assert marks(view)["approval"] == "failed"


def stop_at_approval(lab):
    lab.answers = []
    with pytest.raises(IndexError):
        lab.run()


def test_pending_approval_shows_what_the_run_asks(make_lab):
    lab = make_lab()
    stop_at_approval(lab)
    assert view_run(lab.store).status == "waiting for approval"
    assert marks(view_run(lab.store))["approval"] == "waiting"
    assert view_run(lab.store, active=True).running  # just started, so not locked yet
    request = pending_approval(lab.store)
    assert request == lab.told["user"][0]
    assert request.spec.hidden.target_value == 98.4
    lab.answers = [APPROVE]
    lab.run()
    assert pending_approval(lab.store) is None


def test_the_budget_event_does_not_hold_the_target(make_lab):
    lab = make_lab()
    lab.run()
    assert "98.4" not in (lab.store.path / "events.jsonl").read_text()


def test_words():
    assert [duration(s) for s in (-1, 59.4, 60, 3599, 3660)] == [
        "0s",
        "59s",
        "1m 00s",
        "59m 59s",
        "1h 01m",
    ]
    assert printable("a\x1b[2Jb\u202e\nc") == "a[2Jb\nc"


# Runs in a process of their own


@pytest.fixture
def root(tmp_path):
    return tmp_path / "runs"


def test_a_background_run_waits_for_approval_and_goes_on(root):
    store = launch.new_demo(root)
    assert launch.continue_in_background(store).wait(30) == 130
    assert store.status() == "waiting for approval"
    feedback = Approval(decision=Decision.FEEDBACK, feedback="Look at\nthe table\na")
    assert launch.continue_in_background(store, feedback).wait(30) == 130
    assert store.status() == "waiting for approval"  # a line break can't answer the next question
    assert launch.continue_in_background(store, APPROVE).wait(30) == 0
    assert store.status() == "reproduced"


def test_a_background_run_does_not_load_code_from_the_folder_it_is_in(root, tmp_path):
    (tmp_path / "typer.py").write_text("raise SystemExit(99)")
    assert launch.continue_in_background(launch.new_demo(root)).wait(30) == 130


HOLD = """
import sys, time
from pathlib import Path
from makoto.store import RunStore
with RunStore.open(Path(sys.argv[1]), sys.argv[2]).lock():
    print("ready", flush=True)
    time.sleep(60)
"""


def test_stop_reaches_a_run_started_elsewhere(root):
    store = launch.new_demo(root)
    with pytest.raises(MakotoError):
        launch.stop_run(store)
    worker = subprocess.Popen(
        [sys.executable, "-c", HOLD, root, store.run_id],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    worker.stdout.readline()
    assert store.status() == "running" and store.worker_pid() == worker.pid
    start = time.monotonic()
    launch.stop_run(store)
    worker.wait(10)
    assert time.monotonic() - start < 5
    assert store.status() == "interrupted"


def test_an_old_process_number_is_never_used(root):
    store = launch.new_demo(root)
    with store.lock():
        assert store.worker_pid() == os.getpid()
    assert (store.path / ".lock").read_text() == str(os.getpid())
    assert store.worker_pid() is None


def test_looking_at_a_run_does_not_block_it(root):
    import fcntl

    store = launch.new_demo(root)
    with store.lock():
        pass
    with (store.path / ".lock").open() as file:
        fcntl.flock(file, fcntl.LOCK_SH)
        with pytest.raises(StoreError), store.lock():
            pass
        assert RunStore.open(root, store.run_id).status() == "interrupted"
