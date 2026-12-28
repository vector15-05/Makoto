import asyncio
import signal
import time
from typing import ClassVar

import pytest
from fakes import FakeRunner
from textual.widgets import Input, OptionList, Static

from makoto import launch
from makoto.errors import MakotoError
from makoto.tui import Approve, MakotoApp, NewRun, Question, ReportScreen, Scale
from makoto.view import view_run


@pytest.fixture
def drive(tmp_path):
    """Run a test's steps against the app, in an empty project folder."""

    def run(steps, size=(130, 40)):
        async def go():
            app = MakotoApp(tmp_path / "runs")
            async with app.run_test(size=size) as pilot:
                await pilot.pause()
                await steps(app, pilot)

        asyncio.run(go())

    return run


async def until(pilot, test):
    end = time.monotonic() + 30
    while not test():
        assert time.monotonic() < end, "timed out"
        await pilot.pause(0.05)


def text(app, name):
    """What a part of the app shows, as plain text."""
    widget = app.main.query_one(name, Static)
    return "\n".join(strip.text for strip in widget.render_lines(widget.outer_size.region))


def keys(app):
    return {b.binding.key for b in app.active_bindings.values() if b.binding.show and b.enabled}


def test_the_demo_from_start_to_report(drive):
    async def steps(app, pilot):
        assert app.main.query_one("#welcome").display
        assert {"n", "d", "q"} <= keys(app) and not {"a", "r", "s", "o"} & keys(app)
        await pilot.press("d")
        assert app.shown.running and "s" in keys(app)
        await until(pilot, lambda: app.shown.status == "waiting for approval")
        assert "Press a to check" in text(app, "#pipeline")
        await until(pilot, lambda: not app.jobs)

        await pilot.press("a")
        assert isinstance(app.screen, Approve)
        await pilot.press("escape")
        assert not app.jobs  # closing it is not an answer
        await pilot.press("a", "enter")
        assert not app.jobs  # and neither is a stray Enter
        await pilot.press("a")
        await until(pilot, lambda: app.shown.status == "reproduced")
        assert "93.1%" in text(app, "#result") and "seed 2" in text(app, "#result")
        assert {"o"} <= keys(app) and not {"a", "r", "s"} & keys(app)

        await pilot.press("o")
        assert isinstance(app.screen, ReportScreen)
        await pilot.press("escape")
        assert app.screen is app.main

    drive(steps)


def test_feedback_and_rejection(drive):
    async def steps(app, pilot):
        await pilot.press("d")
        await until(pilot, lambda: app.shown.status == "waiting for approval" and not app.jobs)
        await pilot.press("a", "f", "enter")
        assert isinstance(app.screen, Approve)  # empty feedback is not sent
        await pilot.press(*"again", "enter")
        await until(pilot, lambda: len([x for x in app.shown.lines if "Reader" in x.text]) == 2)
        await until(pilot, lambda: app.shown.status == "waiting for approval" and not app.jobs)
        await pilot.press("a", "r")
        await until(pilot, lambda: app.shown.status == "rejected")
        assert "no code was written" in text(app, "#pipeline")

    drive(steps)


def test_an_outdated_answer_is_not_sent(drive, tmp_path, monkeypatch):
    async def steps(app, pilot):
        await pilot.press("d")
        await until(pilot, lambda: app.shown.status == "waiting for approval" and not app.jobs)
        await pilot.press("a")
        monkeypatch.setattr("makoto.tui.pending_approval", lambda store: None)
        await pilot.press("a")
        assert app.screen is app.main and not app.jobs

    drive(steps)


def test_a_new_run_starts_with_the_chosen_limits(drive, monkeypatch):
    asked = []

    def new_run(root, paper, settings):
        asked.append((paper, settings.seeds))
        if paper == "bad":
            raise MakotoError("No such paper [bold]here")
        return launch.new_demo(root), False

    monkeypatch.setattr("makoto.launch.new_run", new_run)

    async def steps(app, pilot):
        await pilot.press("n")
        problem = app.screen.query_one("#problem", Static)
        await pilot.press("enter")
        assert "Enter a paper" in str(problem.content)
        await pilot.press(*"bad")
        app.screen.query_one("#seeds", Input).value = "1"
        await pilot.press("enter")
        assert "seeds" in str(problem.content) and not asked
        app.screen.query_one("#seeds", Input).value = "2"
        await pilot.press("enter")
        await until(pilot, lambda: "No such paper [bold]here" in str(problem.content))
        app.screen.query_one("#paper", Input).value = "good"
        app.screen.query_one("#paper", Input).focus()
        await pilot.press("enter")
        await until(pilot, lambda: app.screen is app.main)
        assert asked == [("bad", 2), ("good", 2)]
        assert len(app.jobs) == 1 and app.selected.run_id in app.jobs
        await until(pilot, lambda: not app.jobs)

    drive(steps)


def test_closing_the_dialog_while_a_paper_is_fetched(drive, monkeypatch):
    def slow(root, paper, settings):
        time.sleep(0.5)
        raise MakotoError("too late")

    monkeypatch.setattr("makoto.launch.new_run", slow)

    async def steps(app, pilot):
        await pilot.press("n", *"x", "enter", "escape")
        assert not isinstance(app.screen, NewRun)
        await pilot.pause(0.8)
        assert app.screen is app.main

    drive(steps)


def test_text_from_a_paper_is_shown_as_it_is(drive, make_lab, make_spec):
    spec = make_spec(title="[red]Big[/red] [/oops] \x1b[2Jtitle", claim="[@click=app.quit]x[/]")
    lab = make_lab(spec)
    lab.run()

    async def steps(app, pilot):
        assert "[red]Big[/red] [/oops] [2Jtitle" in text(app, "#title")
        assert "[@click=app.quit]x[/]" in text(app, "#title")
        await pilot.press("o")
        await pilot.pause()

    drive(steps)


def test_a_problem_is_shown_and_can_be_resumed(drive, tmp_path):
    store = launch.new_demo(tmp_path / "runs")
    store.console_log.write_text(
        f"Run {store.run_id}\n  Reader: extracting the claim\nThe key was refused.\n\n"
        f"To continue this run later: makoto resume {store.run_id}\n"
    )

    async def steps(app, pilot):
        shown = text(app, "#pipeline")
        assert "The key was refused." in shown and "makoto resume" not in shown
        await pilot.press("r")
        await until(pilot, lambda: app.shown.status == "waiting for approval")

    drive(steps)


def test_stop_and_quit(drive, monkeypatch):
    class Job:
        signals: ClassVar = []
        returncode = None

        def poll(self):
            return self.returncode

        def send_signal(self, number):
            self.signals.append(number)

    monkeypatch.setattr("makoto.launch.continue_in_background", lambda store, answer=None: Job())

    async def steps(app, pilot):
        await pilot.press("d", "s")
        assert isinstance(app.screen, Question)
        await pilot.press("escape")
        assert Job.signals == []
        await pilot.press("s")
        await pilot.click("#stop")
        assert Job.signals == [signal.SIGINT]
        await pilot.press("q")
        assert isinstance(app.screen, Question)
        await pilot.click("#cancel")
        assert app.is_running and app.screen is app.main
        await pilot.press("q")
        await pilot.click("#keep")
        await pilot.pause()
        assert Job.signals == [signal.SIGINT]  # left alone
        assert app._exit

    drive(steps)


def test_runs_from_other_windows_appear_without_losing_the_place(drive, tmp_path):
    first = launch.new_demo(tmp_path / "runs")

    async def steps(app, pilot):
        assert app.selected.run_id == first.run_id
        time.sleep(1.1)  # so that the new run's ID sorts first
        second = launch.new_demo(tmp_path / "runs")
        app.update_view()
        await pilot.pause()
        assert app.main.query_one("#runs", OptionList).option_count == 2
        assert app.selected.run_id == first.run_id
        await pilot.press("up")
        assert app.selected.run_id == second.run_id == app.shown.info.run_id

    drive(steps)


def test_a_small_window(drive, make_lab):
    make_lab().run()

    async def steps(app, pilot):
        shown = text(app, "#pipeline")
        assert "Smoke test" in shown and "Report" in shown
        await pilot.press("n")
        await pilot.pause()

    drive(steps, size=(60, 20))


def test_the_gpu_is_only_measured_while_a_real_run_is_going(drive, make_lab, monkeypatch):
    class Meter:
        on = 0

        def __init__(self, baseline):
            self.recent_gb = [1.0, 2.5]

        def __enter__(self):
            Meter.on += 1
            return self

        def __exit__(self, *_):
            Meter.on -= 1

    from makoto.gpu import GpuMemory

    monkeypatch.setattr("makoto.tui.PeakMemory", Meter)
    monkeypatch.setattr("makoto.tui.read_memory", lambda: GpuMemory("GPU", 4, 1, 3))
    lab = make_lab()

    async def steps(app, pilot):
        assert Meter.on == 0
        with lab.store.lock():
            app.update_view()
            await pilot.pause()
            assert Meter.on == 1 and "2.50 of 4.00 GB" in text(app, "#memory")
        app.update_view()
        assert Meter.on == 0

    drive(steps)


def test_the_scale_puts_values_in_order():
    drawn = Scale([73.7, 72.7], 92.5, 0.5).draw(60).plain
    line = drawn.splitlines()[1]
    assert len(line) == 60 and line.count("●") == 2
    assert line.rindex("●") < line.index("━") < line.index("┃")
    assert Scale([5.0], 5.0, 0).draw(20).plain.splitlines()[1].count("●") == 1


def test_fake_runs_can_be_shown_at_every_step(drive, make_lab):
    """No state of a run may crash the app."""
    lab = make_lab(runner=FakeRunner({(1, "smoke", 0): "out_of_memory"}))
    views = []
    real = lab.store.log_event

    def log(step, **details):
        real(step, **details)
        views.append(view_run(lab.store))

    lab.store.log_event = log
    lab.run()

    async def steps(app, pilot):
        for view in views:
            app.show(view, lab.store)
            await pilot.pause()

    drive(steps)
    assert len(views) > 12
