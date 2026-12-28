import asyncio
import json
import os
import shutil
import sys

import pytest
from fakes import FakeRunner
from mcp import Client, StdioServerParameters, stdio_client

from makoto import launch
from makoto.mcp_server import build_server


def ask(target, name, **arguments):
    async def go():
        async with Client(target) as client:
            return await client.call_tool(name, arguments)

    return asyncio.run(go())


def text(result):
    return "\n".join(block.text for block in result.content)


@pytest.fixture
def finished(make_lab):
    lab = make_lab(runner=FakeRunner({(1, "smoke", 0): "error"}))
    lab.run()
    return lab.store


@pytest.fixture
def server(finished):
    return build_server(finished.root)


def snapshot(folder):
    return {
        path: (path.stat().st_mtime_ns, path.read_bytes() if path.is_file() else b"")
        for path in folder.rglob("*")
    }


def test_there_are_only_the_four_reading_tools(server):
    async def go():
        async with Client(server) as client:
            tools = (await client.list_tools()).tools
            assert {t.name for t in tools} == {"list_runs", "get_spec", "get_report", "get_logs"}
            assert all(t.annotations.read_only_hint and t.description for t in tools)

    asyncio.run(go())


def test_reading_changes_nothing(server, finished):
    before = snapshot(finished.root)
    for name in ("get_spec", "get_report", "get_logs"):
        assert not ask(server, name, run_id=finished.run_id).is_error
    assert not ask(server, "list_runs").is_error
    assert snapshot(finished.root) == before


def test_list_runs(server, finished):
    (finished.root / "broken").mkdir()
    (finished.root / "broken" / "run.json").write_text("{")
    listed = ask(server, "list_runs").structured_content["result"]
    assert [run["status"] for run in listed] == ["unreadable", "reproduced"]
    assert listed[1]["run_id"] == finished.run_id and listed[1]["paper"] == "paper"


def test_no_runs_folder(tmp_path):
    server = build_server(tmp_path / "runs")
    assert ask(server, "list_runs").structured_content["result"] == []
    assert not (tmp_path / "runs").exists()


def test_the_spec_and_logs_hide_the_target(server, finished):
    spec = text(ask(server, "get_spec", run_id=finished.run_id))
    assert "MNIST" in spec
    assert not any(word in spec for word in ("98.4", "target_value", "tolerance", "Table 2"))
    logs = text(ask(server, "get_logs", run_id=finished.run_id))
    assert "98.4" not in logs and "failed near [hidden]" in logs
    assert "Seed 1 finished: 98.5%" in logs and "Attempt 1, smoke run, seed 0: error" in logs


def test_the_app_log_is_not_given_out(server, finished):
    finished.console_log.write_text("Target 98.4 in a table")
    assert "in a table" not in text(ask(server, "get_logs", run_id=finished.run_id))


def test_logs_are_cut_marked_and_cleaned(server, finished):
    path = finished.path / "attempts/2/results/full-0.json"
    data = json.loads(path.read_text())
    data["log_tail"] = "start" + "x" * 3000 + "\x1b[2J ends with 98.4"
    path.write_text(json.dumps(data))
    logs = text(ask(server, "get_logs", run_id=finished.run_id))
    assert "startx" not in logs and "\x1b" not in logs
    assert "ends with [hidden]\n</untrusted-" in logs


def test_the_report_needs_a_finished_run(server, finished):
    assert "**Verdict: reproduced.**" in text(ask(server, "get_report", run_id=finished.run_id))
    waiting = launch.new_demo(finished.root)
    for name, problem in (("get_report", "no report yet"), ("get_spec", "no spec yet")):
        result = ask(server, name, run_id=waiting.run_id)
        assert result.is_error and problem in text(result)


@pytest.mark.parametrize("name", ["get_spec", "get_report", "get_logs"])
@pytest.mark.parametrize(
    "run_id", ["../secret", "..", ".", "", "/etc", "a/../../secret", "a\\b", "x\0y", "secret\n"]
)
def test_run_ids_cannot_name_other_folders(server, finished, name, run_id):
    secret = finished.root.parent / "secret"
    shutil.copytree(finished.path, secret)
    result = ask(server, name, run_id=run_id)
    assert result.is_error and "MNIST" not in text(result)


@pytest.mark.parametrize("inside", ["", "report.md", "attempts", "attempts/2/results/full-0.json"])
def test_links_are_not_followed(server, finished, tmp_path, inside):
    real = finished.path / inside
    moved = tmp_path / "elsewhere"
    os.rename(real, moved)
    real.symlink_to(moved)
    for name in ("get_spec", "get_report", "get_logs"):
        result = ask(server, name, run_id=finished.run_id)
        assert result.is_error and "links to other places" in text(result)


def test_unexpected_errors_give_nothing_away(server, finished):
    (finished.path / "run.json").write_text('{"secret": 1}')
    result = ask(server, "get_logs", run_id=finished.run_id)
    assert result.is_error and "secret" not in text(result)


def test_the_command_speaks_the_protocol(finished):
    command = StdioServerParameters(
        command=sys.executable, args=["-P", "-m", "makoto", "mcp"], cwd=str(finished.root.parent)
    )
    result = ask(stdio_client(command), "list_runs")
    assert result.structured_content["result"][0]["run_id"] == finished.run_id
