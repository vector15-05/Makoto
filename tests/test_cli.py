import json

import pytest
from typer.testing import CliRunner

from makoto import demo
from makoto.cli import app
from makoto.schemas import RunStatus


@pytest.fixture
def cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def call(*arguments, answers=""):
        return CliRunner().invoke(app, arguments, input=answers)

    return call


def only_run(tmp_path):
    (path,) = tmp_path.glob("runs/*/run.json")
    return path.parent


def test_demo_from_start_to_report(cli, tmp_path):
    result = cli("demo", answers="a\n")
    assert result.exit_code == 0, result.output
    assert "Verdict: reproduced" in result.output
    run = only_run(tmp_path)
    data = json.loads((run / "report.json").read_text())
    smoke, *_ = data["record"]["attempts"][0]["results"]
    assert smoke["status"] == "error" and "TypeError" in smoke["log_tail"]
    values = [r["metric_value"] for r in data["record"]["attempts"][1]["results"][1:]]
    assert len(values) == 3 and len(set(values)) > 1  # measured, and the seed matters
    assert data["outcome"]["warnings"] == []

    printed = cli("report", run.name)
    assert printed.output == (run / "report.md").read_text()
    assert "made up" in printed.output
    listed = cli("list")
    assert run.name in listed.output and "reproduced" in listed.output


def test_demo_can_be_stopped_at_approval_and_resumed(cli, tmp_path):
    stopped = cli("demo")
    run = only_run(tmp_path)
    assert stopped.exit_code == 130
    assert f"makoto resume {run.name}" in stopped.output
    assert "waiting for approval" in " ".join(cli("report", run.name).output.split())
    assert "Verdict: reproduced" in cli("resume", run.name, answers="a\n").output


def test_reject(cli, tmp_path):
    result = cli("demo", answers="r\n")
    assert result.exit_code == 0 and "Rejected" in result.output
    assert "rejected" in cli("list").output


def test_unclear_answers_are_asked_again(cli):
    result = cli("demo", answers="\nwhat\nf\nLook again\na\n")
    assert "Verdict: reproduced" in result.output
    assert result.output.count("Reader: extracting") == 2


@pytest.mark.parametrize(
    "arguments",
    [
        ("run", "x", "--seeds", "1"),
        ("run", "x", "--max-gpu-minutes", "0"),
        ("run", "x", "--max-gpu-minutes", "nan"),
        ("run", "x", "--max-attempts", "0"),
        ("run", "x"),
        ("resume", "missing"),
        ("report", "../../etc"),
    ],
)
def test_bad_requests_fail_without_creating_a_run(cli, tmp_path, arguments):
    result = cli(*arguments)
    assert result.exit_code in (1, 2)
    assert "Traceback" not in result.output
    assert not (tmp_path / "runs").exists()


def test_list_without_runs(cli):
    assert "no runs" in cli("list").output


def test_demo_runner_refuses_other_code(tmp_path):
    (tmp_path / "prepare.py").write_text("print('hello')")
    with pytest.raises(PermissionError):
        demo.DemoRunner().prepare(tmp_path, tmp_path, 10)


def test_demo_runner_stops_at_the_time_limit(tmp_path):
    (tmp_path / "prepare.py").write_text(demo.PREPARE)
    assert demo.DemoRunner().prepare(tmp_path, tmp_path, 0.001).status is RunStatus.TIMEOUT


def test_the_broken_script_differs_from_the_working_one():
    assert demo.BROKEN_EXPERIMENT != demo.EXPERIMENT


def test_without_a_command_the_app_opens_only_in_a_terminal(cli, tmp_path, monkeypatch):
    result = cli()
    assert result.exit_code == 0 and "Usage" in result.output
    assert not (tmp_path / "runs").exists()
