"""The app that opens when `makoto` is run without a command.

It only shows what is in the run folder. Each run works in a process of its own, so closing the
app doesn't stop it, and runs started in another terminal can be watched here too.
"""

import signal
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from rich.console import Group
from rich.table import Table
from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.theme import Theme
from textual.widgets import (
    Button,
    Footer,
    Input,
    Label,
    Markdown,
    OptionList,
    Sparkline,
    Static,
)
from textual.widgets.option_list import Option

from makoto import launch
from makoto.errors import MakotoError
from makoto.gpu import GpuMemory, PeakMemory, read_memory
from makoto.graph import Approval, ApprovalRequest, Decision, pending_approval
from makoto.report import format_difference, format_value
from makoto.state import Settings
from makoto.store import RunStore
from makoto.view import (
    STEPS,
    Mark,
    RunView,
    approval_rows,
    duration,
    printable,
    view_run,
)

INK, PAPER, DIM, SEAL = "#15161a", "#e9e4d8", "#8d8a83", "#e4572e"
MOSS, OCHRE, ROSE, SKY = "#8fb573", "#e0b04c", "#e5738a", "#7fb0cf"

THEME = Theme(
    name="makoto",
    primary=SEAL,
    secondary=SKY,
    accent=OCHRE,
    success=MOSS,
    warning=OCHRE,
    error=ROSE,
    foreground=PAPER,
    background=INK,
    surface="#1c1d22",
    panel="#26272e",
    variables={"border": "#3a3b43", "footer-key-foreground": SEAL},
)

# Every mark has its own shape, so nothing depends on telling the colours apart.
MARKS = {
    Mark.TODO: ("○", DIM),
    Mark.ACTIVE: ("●", SEAL),
    Mark.WAITING: ("◆", OCHRE),
    Mark.PAUSED: ("‖", OCHRE),
    Mark.DONE: ("✓", MOSS),
    Mark.PARTIAL: ("◐", OCHRE),
    Mark.FAILED: ("✗", ROSE),
}
STATUSES = {
    "running": ("●", SEAL),
    "waiting for approval": ("◆", OCHRE),
    "interrupted": ("‖", OCHRE),
    "rejected": ("✗", DIM),
    "reproduced": ("✓", MOSS),
    "partly reproduced": ("◐", OCHRE),
    "not reproduced": ("✗", ROSE),
    "inconclusive": ("?", SKY),
}
STOPPED = (130, -signal.SIGINT)  # how a run ends after Ctrl+C, or if it still was starting
UNFINISHED = ("running", "waiting for approval", "interrupted", "rejected")


class Dialog(ModalScreen):
    """A box on top of the app. Escape closes it without doing anything."""

    BINDINGS = [Binding("escape", "dismiss", "Close")]


class NewRun(Dialog):
    """Asks for a paper and the limits, and stays open until the paper has been fetched."""

    AUTO_FOCUS = "#paper"
    LIMITS = {
        "seeds": ("Seeds", int),
        "max_gpu_minutes": ("GPU minutes in total", float),
        "run_timeout_minutes": ("Minutes per seed", float),
        "max_attempts": ("Attempts", int),
        "max_audit_revisions": ("Audit revisions", int),
    }

    def __init__(self, root: Path) -> None:
        super().__init__()
        self.root = root

    def compose(self) -> ComposeResult:
        with VerticalScroll(classes="box"):
            yield Label("Start a reproduction", classes="heading")
            yield Label("arXiv ID, or the path of a PDF or text file")
            yield Input(placeholder="1607.01759", id="paper")
            with Vertical(id="limits"):
                for name, (label, kind) in self.LIMITS.items():
                    with Horizontal(classes="limit"):
                        yield Label(label)
                        value = str(Settings.model_fields[name].default)
                        yield Input(
                            value,
                            type="integer" if kind is int else "number",
                            id=name,
                            compact=True,
                        )
            problem = Static(id="problem", markup=False)
            problem.display = False
            yield problem
            with Horizontal(classes="buttons"):
                yield Button("Start", variant="primary", id="start")
                yield Button("Cancel", id="cancel")

    @on(Button.Pressed, "#cancel")
    def cancel(self) -> None:
        self.dismiss()

    @on(Button.Pressed, "#start")
    @on(Input.Submitted)
    def submit(self) -> None:
        paper = self.query_one("#paper", Input).value.strip()
        if not paper:
            self.show_problem("Enter a paper first.")
            return
        values = {}
        for name, (label, kind) in self.LIMITS.items():
            try:
                values[name] = kind(self.query_one(f"#{name}", Input).value)
            except ValueError:
                self.show_problem(f"{label} needs a number.")
                return
        try:
            settings = launch.make_settings(**values)
        except MakotoError as error:
            self.show_problem(str(error))
            return
        self.set_busy(True)
        self.fetch(paper, settings)

    @work(thread=True)
    def fetch(self, paper: str, settings: Settings) -> None:
        try:
            store, was_cut = launch.new_run(self.root, paper, settings)
        except (MakotoError, OSError) as error:
            self.app.call_from_thread(self.fetch_failed, str(error))
            return
        self.app.call_from_thread(self.fetched, store, was_cut)

    def fetched(self, store: RunStore, was_cut: bool) -> None:
        if was_cut:
            self.app.notify("The paper is very long, so only its first part will be read.")
        if self.is_current:
            self.dismiss(store)
        else:  # the dialog was closed in the meantime
            self.app.notify("The paper is ready. Choose its run and press r to start it.")

    def fetch_failed(self, problem: str) -> None:
        self.set_busy(False)
        self.show_problem(problem)

    def set_busy(self, busy: bool) -> None:
        self.query_one("#start", Button).disabled = busy
        for box in self.query(Input):
            box.disabled = busy
        self.show_problem("Fetching the paper…" if busy else "")

    def show_problem(self, text: str) -> None:
        box = self.query_one("#problem", Static)
        box.update(printable(text))
        box.display = bool(text)


class Approve(Dialog):
    """Shows what will be tested. Nothing is written or run until the user agrees."""

    BINDINGS = [
        Binding("a", "approve", "Approve"),
        Binding("f", "feedback", "Give feedback"),
        Binding("r", "reject", "Reject"),
    ]
    AUTO_FOCUS = "#details"  # so the arrow keys scroll, and Enter does nothing

    def __init__(self, request: ApprovalRequest) -> None:
        super().__init__()
        self.request = request

    def compose(self) -> ComposeResult:
        with Vertical(classes="box wide"):
            yield Label("Check this before any code is written", classes="heading")
            with VerticalScroll(id="details"):
                yield Static(_approval_table(self.request))
            yield Input(placeholder="What should the Reader change? Enter sends it.", id="feedback")
            with Horizontal(classes="buttons"):
                yield Button("Approve (a)", variant="primary", id="approve")
                yield Button("Feedback (f)", id="give-feedback")
                yield Button("Reject (r)", id="reject")
                yield Button("Later (esc)", id="later")

    def on_mount(self) -> None:
        self.query_one("#feedback").display = False

    @on(Button.Pressed, "#approve")
    def action_approve(self) -> None:
        self.dismiss(Approval(decision=Decision.APPROVE))

    @on(Button.Pressed, "#reject")
    def action_reject(self) -> None:
        self.dismiss(Approval(decision=Decision.REJECT))

    @on(Button.Pressed, "#give-feedback")
    def action_feedback(self) -> None:
        box = self.query_one("#feedback", Input)
        box.display = True
        box.focus()

    @on(Button.Pressed, "#later")
    def later(self) -> None:
        self.dismiss()

    @on(Input.Submitted, "#feedback")
    def send(self, event: Input.Submitted) -> None:
        if text := event.value.strip():
            self.dismiss(Approval(decision=Decision.FEEDBACK, feedback=text))


class Question(Dialog):
    """A question with a few answers. Gives the chosen answer's name, or None."""

    def __init__(self, question: str, detail: str, answers: dict[str, str]) -> None:
        super().__init__()
        self.question = question
        self.detail = detail
        self.answers = answers

    def compose(self) -> ComposeResult:
        with Vertical(classes="box"):
            yield Label(self.question, classes="heading")
            yield Static(self.detail, markup=False)
            with Horizontal(classes="buttons"):
                for name, label in self.answers.items():
                    yield Button(label, id=name)
                yield Button("Cancel", id="cancel")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(None if event.button.id == "cancel" else event.button.id)


class ReportScreen(Dialog):
    """A finished report, to read and scroll through."""

    BINDINGS = [Binding("q", "dismiss", "Close")]
    AUTO_FOCUS = ".box"

    def __init__(self, text: str) -> None:
        super().__init__()
        self.text = text

    def compose(self) -> ComposeResult:
        with VerticalScroll(classes="box full"):
            # The text partly comes from the paper, so its links must not open anything.
            yield Markdown(printable(self.text), open_links=False)


class MakotoApp(App):
    TITLE = "Makoto"
    CSS_PATH = "tui.tcss"
    HORIZONTAL_BREAKPOINTS = [(0, "-narrow"), (110, "-wide")]
    BINDINGS = [
        Binding("a", "approve", "Check and approve"),
        Binding("o", "report", "Report"),
        Binding("r", "resume", "Resume"),
        Binding("s", "stop", "Stop"),
        Binding("n", "new", "New"),
        Binding("d", "demo", "Demo"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(self, root: Path) -> None:
        super().__init__()
        self.root = root
        self.jobs: dict[str, subprocess.Popen] = {}  # runs started from here
        self.shown: RunView | None = None
        self.meter: PeakMemory | None = None
        self.gpu: GpuMemory | None = None
        self.labels: dict[str, Text] = {}  # the run list as it is on screen
        self.finished: dict[str, Text] = {}  # list entries that can't change any more

    def compose(self) -> ComposeResult:
        with Horizontal(id="top"):
            yield Static(" 誠 ", id="seal")
            yield Static("makoto", id="name")
            yield Static("does the claim hold up?", id="motto")
        with Horizontal(id="body"):
            yield OptionList(id="runs", markup=False)
            yield Static(_welcome(), id="welcome")
            with VerticalScroll(id="run", can_focus=False):
                yield Static(id="title")
                yield Static(id="pipeline", classes="card")
                with Horizontal(id="cards"):
                    yield Static(id="result", classes="card")
                    with Vertical(id="use", classes="card"):
                        yield Static(id="time")
                        yield Static(id="memory")
                        yield Sparkline(id="graph", summary_function=max)
                yield Static(id="log", classes="card")
        yield Footer()

    def on_mount(self) -> None:
        self.register_theme(THEME)
        self.theme = "makoto"
        for name, title in {
            "runs": "Runs",
            "pipeline": "Progress",
            "result": "Seeds",
            "use": "Budget",
            "log": "Activity",
        }.items():
            self.query_one(f"#{name}").border_title = title
        self.query_one("#runs").focus()
        self.update_view()
        self.set_interval(1, self.update_view)

    def on_unmount(self) -> None:
        self.watch_gpu(False)

    # What is on screen

    @property
    def main(self) -> Screen:
        """The screen under any open dialog."""
        return self.screen_stack[0]

    @property
    def selected(self) -> RunStore | None:
        option = self.main.query_one("#runs", OptionList).highlighted_option
        return RunStore(self.root, option.id) if option else None

    @on(OptionList.OptionHighlighted, "#runs")
    def update_view(self) -> None:
        self.check_jobs()
        self.update_list()
        store = self.selected
        self.main.query_one("#welcome").display = store is None
        self.main.query_one("#run").display = store is not None
        if store:
            self.shown = view_run(store, active=store.run_id in self.jobs)
            self.show(self.shown, store)
        self.refresh_bindings()

    def update_list(self) -> None:
        options = self.main.query_one("#runs", OptionList)
        stores = RunStore.all(self.root)
        labels = {store.run_id: self.label(store) for store in stores}
        if labels.keys() != self.labels.keys():
            chosen = options.highlighted_option.id if options.highlighted_option else None
            with self.prevent(OptionList.OptionHighlighted):
                options.clear_options()
                options.add_options([Option(text, id=name) for name, text in labels.items()])
                if labels:
                    options.highlighted = (
                        options.get_option_index(chosen) if chosen in labels else 0
                    )
        else:
            for name, text in labels.items():
                if text != self.labels[name]:
                    options.replace_option_prompt(name, text)
        self.labels = labels

    def label(self, store: RunStore) -> Text:
        if store.run_id in self.finished:
            return self.finished[store.run_id]
        info, status = store.info, store.status()
        if store.run_id in self.jobs and status in UNFINISHED:
            status = "running"
        spec = store.read_spec()
        icon, colour = STATUSES[status]
        text = Text()
        text.append(f"{icon} ", colour)
        text.append(printable(spec.public.title if spec else info.paper).replace("\n", " "))
        text.append(f"\n  {status}", colour)
        text.append(f"  {_local(info.started):%d %b %H:%M}", DIM)
        if status not in UNFINISHED:
            self.finished[store.run_id] = text
        return text

    def show(self, view: RunView, store: RunStore) -> None:
        self.watch_gpu(view.running and not view.info.demo)
        for name, content in {
            "title": _title(view),
            "pipeline": _pipeline(view, self.activity(view, store)),
            "result": _result(view),
            "time": _budget(view),
            "memory": _memory(view, self.gpu, self.meter),
            "log": _log(view),
        }.items():
            self.main.query_one(f"#{name}", Static).update(content)
        graph = self.main.query_one("#graph", Sparkline)
        graph.display = bool(self.meter and self.meter.recent_gb)
        if graph.display:
            # The first two values fix the scale, so the graph can't exaggerate small changes.
            total = self.gpu.total_gb if self.gpu else max(self.meter.recent_gb)
            graph.data = [0, total, *self.meter.recent_gb][-300:]

    def activity(self, view: RunView, store: RunStore) -> str:
        """What the run last said, such as that it is waiting for a busy model."""
        if view.running and view.step == "approval":
            here = store.run_id in self.jobs
            return "Getting ready" if here else "Waiting for an answer in its own terminal"
        if view.status not in ("running", "interrupted") or not store.console_log.exists():
            return ""
        text = store.console_log.read_text(encoding="utf-8", errors="replace")
        lines = [line.strip() for line in printable(text).splitlines() if line.strip()]
        lines = [line for line in lines if not line.startswith(("Run ", "Stopped."))]
        if view.running:
            return lines[-1] if lines else "Starting"
        problem = [line for line in lines if "makoto resume" not in line]
        return "\n".join(problem[-4:])

    def watch_gpu(self, wanted: bool) -> None:
        """Measure only while something runs: asking keeps a laptop's GPU from sleeping."""
        if wanted and not self.meter:
            try:
                self.gpu = self.gpu or read_memory()
                self.meter = PeakMemory(0).__enter__()
            except (MakotoError, OSError):
                self.meter = None
        elif not wanted and self.meter:
            self.meter.__exit__()
            self.meter = None

    # What the user can do

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Show only the keys that do something for the selected run."""
        status = self.shown.status if self.shown and self.selected else None
        match action:
            case "approve":
                return status == "waiting for approval"
            case "resume":
                return status == "interrupted"
            case "stop":
                return status == "running"
            case "report":
                return status is not None and status not in UNFINISHED
        return True

    @on(OptionList.OptionSelected, "#runs")
    def open_run(self) -> None:
        """Enter does whatever the run needs next."""
        if self.check_action("approve", ()):
            self.action_approve()
        elif self.check_action("report", ()):
            self.action_report()

    def action_new(self) -> None:
        self.push_screen(NewRun(self.root), self.begin)

    def action_demo(self) -> None:
        self.begin(launch.new_demo(self.root))

    def begin(self, store: RunStore | None) -> None:
        if store:
            self.go_on(store)
            self.update_list()
            options = self.main.query_one("#runs", OptionList)
            options.highlighted = options.get_option_index(store.run_id)

    def action_resume(self) -> None:
        self.go_on(self.selected)

    def action_approve(self) -> None:
        store = self.selected
        request = pending_approval(store)
        if request is None:
            self.notify("This run isn't waiting for an answer any more.")
            return

        def answered(answer: Approval | None) -> None:
            if answer is None:
                return
            if store.run_id in self.jobs or pending_approval(store) != request:
                self.notify("The run changed while you were reading. Please check it again.")
                return
            self.go_on(store, answer)

        self.push_screen(Approve(request), answered)

    def action_report(self) -> None:
        self.push_screen(ReportScreen(self.selected.read_report()))

    def action_stop(self) -> None:
        store = self.selected

        def answered(answer: str | None) -> None:
            if answer:
                self.stop(store)

        detail = "Finished seeds are kept. The seed that is running now will start again."
        self.push_screen(Question("Stop this run?", detail, {"stop": "Stop it"}), answered)

    async def action_quit(self) -> None:
        self.check_jobs()
        if not self.jobs:
            self.exit()
            return

        def answered(answer: str | None) -> None:
            if answer == "stop":
                for run_id in self.jobs:
                    self.stop(RunStore(self.root, run_id))
            if answer:
                self.exit()

        detail = "It can go on without the app. Open the app again to see how it is doing."
        answers = {"keep": "Keep it running", "stop": "Stop it"}
        self.push_screen(Question("A run is still going", detail, answers), answered)

    def go_on(self, store: RunStore, answer: Approval | None = None) -> None:
        self.jobs[store.run_id] = launch.continue_in_background(store, answer)
        self.update_view()

    def stop(self, store: RunStore) -> None:
        try:
            if job := self.jobs.get(store.run_id):
                job.send_signal(signal.SIGINT)  # also works before it has taken hold of the run
            else:
                launch.stop_run(store)
        except (MakotoError, ProcessLookupError) as error:
            self.notify(str(error), severity="error", markup=False)

    def check_jobs(self) -> None:
        """Notice runs that ended, and say what they need."""
        for run_id, process in list(self.jobs.items()):
            if process.poll() is None:
                continue
            del self.jobs[run_id]
            store = RunStore(self.root, run_id)
            status = store.status()
            bad = status == "interrupted" and process.returncode not in STOPPED
            if bad:
                self.notify("The run stopped because of a problem.", severity="error")
            elif (
                self.selected is None or self.selected.run_id != run_id
            ):  # otherwise it is on screen already
                self.notify(f"{run_id}: {status}", markup=False)


def _title(view: RunView) -> Text:
    icon, colour = STATUSES[view.status]
    public = view.spec.public if view.spec else None
    text = Text()
    text.append(f" {icon} {view.status.upper()} ", f"bold {INK} on {colour}")
    text.append(f"  {view.info.run_id}\n", DIM)
    text.append(printable(public.title if public else view.info.paper) + "\n", "bold")
    text.append(printable(public.claim) if public else "The claim has not been extracted yet.", DIM)
    return text


def _pipeline(view: RunView, activity: str) -> Group:
    return Group(Stages(view.stages), _now(view, activity))


class Stages:
    """The steps in order. A narrow window breaks the line between two steps, not inside one."""

    def __init__(self, stages: dict[str, Mark]) -> None:
        self.stages = stages

    def __rich_console__(self, console, options):
        text, used = Text(), 0
        for name, mark in self.stages.items():
            icon, colour = MARKS[mark]
            step = f"{icon} {STEPS[name]}"
            if used and used + 3 + len(step) > options.max_width:
                text.append("\n")
                used = 0
            elif used:
                text.append(" ─ ", DIM)
                used += 3
            text.append(step, colour)
            used += len(step)
        yield text


def _now(view: RunView, activity: str) -> Text:
    text = Text()
    text.append("\n")
    settings = view.info.settings
    if view.status == "waiting for approval":
        text.append("Press a to check the claim and approve it", f"bold {OCHRE}")
    elif view.running:
        elapsed = duration((datetime.now(UTC) - view.step_started).total_seconds())
        text.append(activity or f"{STEPS.get(view.step, 'Lead')} at work", "bold")
        text.append(f"  {elapsed}  ", SEAL)
        text.append(f"attempt {view.attempt} of {settings.max_attempts}", DIM)
    elif view.status == "interrupted":
        text.append(activity or "This run was interrupted.", ROSE if activity else PAPER)
        text.append("\nPress r to continue where it stopped", f"bold {OCHRE}")
    elif view.status == "rejected":
        text.append("You rejected the claim, so no code was written.")
    else:
        text.append(f"Finished after {_attempts(view.attempt)}. Press o to read the report")
    return text


def _result(view: RunView) -> Group:
    unit = view.spec.public.metric_unit if view.spec else None
    table = Table.grid(padding=(0, 2))
    for seed in view.seeds:
        icon, colour = MARKS[seed.mark]
        result = seed.result
        if result and seed.mark is Mark.DONE:
            value = Text(format_value(result.metric_value, unit), "bold")
            detail = duration(result.duration_seconds)
            if result.peak_vram_gb:
                detail += f", {result.peak_vram_gb:.2f} GB"
        elif result:
            value, detail = Text(result.status.replace("_", " "), ROSE), ""
        elif seed.mark is Mark.ACTIVE:
            elapsed = (datetime.now(UTC) - view.step_started).total_seconds()
            value, detail = Text("running", SEAL), duration(elapsed)
        else:
            value, detail = Text("not run yet", DIM), ""
        table.add_row(Text(f"{icon} seed {seed.number}", colour), value, Text(detail, DIM))
    if not view.spec:
        return Group(table)

    hidden = view.spec.hidden
    numbers = Text("\n")
    numbers.append("target  ", DIM)
    numbers.append(format_value(hidden.target_value, unit), f"bold {OCHRE}")
    numbers.append(f"  ± {format_difference(hidden.tolerance, unit)}\n", DIM)
    parts = [table, numbers]
    if view.mean is not None:
        done = len(view.values) == len(view.seeds)
        numbers.append("mean    " if done else "so far  ", DIM)
        numbers.append(format_value(float(f"{view.mean:.4g}"), unit), "bold")
        parts.append(Scale(view.values, hidden.target_value, hidden.tolerance))
    return Group(*parts)


class Scale:
    """Draws each seed against the target and its tolerance on one line."""

    def __init__(self, values: list[float], target: float, tolerance: float) -> None:
        self.values = values
        self.target = target
        self.tolerance = tolerance

    def __rich_console__(self, console, options):
        yield self.draw(min(options.max_width, 60))

    def draw(self, width: int) -> Text:
        low = min(*self.values, self.target - self.tolerance)
        high = max(*self.values, self.target + self.tolerance)
        room = (high - low) * 0.05 or 1
        low, high = low - room, high + room

        def place(value: float) -> int:
            return round((value - low) / (high - low) * (width - 1))

        cells = [("─", DIM)] * width
        for column in range(
            place(self.target - self.tolerance), place(self.target + self.tolerance) + 1
        ):
            cells[column] = ("━", OCHRE)
        cells[place(self.target)] = ("┃", f"bold {OCHRE}")
        for value in self.values:
            cells[place(value)] = ("●", PAPER)
        text = Text("\n")
        for cell in cells:
            text.append(*cell)
        text.append("\n● seed   ", PAPER)
        text.append("┃ target", OCHRE)
        return text


def _budget(view: RunView) -> Text:
    settings = view.info.settings
    used = view.gpu_seconds
    if view.running and view.step in ("smoke_test", "full_run"):
        used += (datetime.now(UTC) - view.step_started).total_seconds()
    text = Text("GPU time  ", DIM)
    text.append(duration(used), "bold")
    text.append(f" of {duration(settings.max_gpu_minutes * 60)}\n", DIM)
    text.append_text(_bar(used / (settings.max_gpu_minutes * 60)))
    text.append("\nAttempts  ", DIM)
    text.append(f"{view.attempt}", "bold")
    text.append(f" of {settings.max_attempts}", DIM)
    text.append("   Tokens  ", DIM)
    text.append(f"{view.tokens:,}\n", "bold")
    return text


def _memory(view: RunView, gpu: GpuMemory | None, meter: PeakMemory | None) -> Text:
    if view.info.demo:
        return Text("The demo doesn't use the GPU.", DIM)
    text = Text("GPU memory  ", DIM)
    if gpu and meter and meter.recent_gb:
        text.append(f"{meter.recent_gb[-1]:.2f}", "bold")
        text.append(f" of {gpu.total_gb:.2f} GB in use", DIM)
    else:
        peaks = [seed.result.peak_vram_gb or 0 for seed in view.seeds if seed.result]
        text.append(f"{max(peaks):.2f} GB at most" if peaks else "not measured yet")
    if view.vram_budget_gb is not None:
        text.append(f"\nAn experiment may use {view.vram_budget_gb:.2f} GB", DIM)
    return text


def _bar(share: float, width: int = 28) -> Text:
    filled = min(width, round(share * width))
    text = Text("━" * filled, SEAL if share < 0.9 else ROSE)
    text.append("━" * (width - filled), "#3a3b43")
    return text


def _log(view: RunView) -> Text:
    if not view.lines:
        return Text("Nothing has happened yet.", DIM)
    text = Text()
    for line in reversed(view.lines):  # newest first, so it is visible without scrolling
        icon, colour = {True: ("✓", MOSS), False: ("✗", ROSE), None: ("·", DIM)}[line.good]
        text.append(f"{_local(line.time):%H:%M:%S}  ", DIM)
        text.append(f"{icon} ", colour)
        text.append(f"{printable(line.text)}\n")
    text.rstrip()
    return text


def _approval_table(request: ApprovalRequest) -> Table:
    table = Table.grid(padding=(0, 2, 1, 0))
    table.add_column(no_wrap=True)
    table.add_column()
    colours = {"Target": OCHRE, "Tolerance": OCHRE, "Assumption": SKY, "Warning": ROSE}
    for name, value in approval_rows(request):
        colour = colours.get(name, DIM)
        warning = name == "Warning"
        table.add_row(Text(name, colour), Text(printable(value), colour if warning else ""))
    return table


def _welcome() -> Text:
    text = Text()
    text.append(" 誠 \n", f"bold {PAPER} on {SEAL}")
    text.append("\nGive Makoto a paper.\n", "bold")
    text.append("It tests one claim on your own GPU and tells you if it held up.\n\n", DIM)
    text.append("n", f"bold {SEAL}")
    text.append("  start with a paper\n")
    text.append("d", f"bold {SEAL}")
    text.append("  try the demo, which needs no key and no GPU\n")
    return text


def _attempts(number: int) -> str:
    return f"{number} attempt{'' if number == 1 else 's'}"


def _local(time: datetime) -> datetime:
    return time.astimezone()
