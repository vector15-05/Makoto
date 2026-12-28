"""The `makoto` command."""

from pathlib import Path
from typing import Annotated, NoReturn

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table
from rich.text import Text

from makoto import doctor as checks
from makoto import sandbox
from makoto.agents.real import real_agents
from makoto.config import load_config
from makoto.demo import PAPER, PAPER_TEXT, DemoRunner, demo_agents
from makoto.errors import MakotoError
from makoto.graph import Approval, ApprovalRequest, Decision, run_workflow
from makoto.models import ModelClient
from makoto.paper import load_paper
from makoto.report import format_difference, format_value
from makoto.runner import DockerRunner
from makoto.schemas import ValueSource
from makoto.state import Settings
from makoto.store import RunStore
from makoto.verdict import MIN_SUCCESSFUL_SEEDS

RUNS = Path("runs")

app = typer.Typer(
    help="Reproduce one claim from a machine learning paper on your own GPU.",
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)
console = Console()


@app.command()
def doctor() -> None:
    """Check Docker, GPU access, the sandbox image and the model settings."""
    failed = False
    for check in checks.run_checks(RUNS):
        failed |= not check.passed
        _say(f"{'ok  ' if check.passed else 'FAIL'}  {check.name}: {check.detail}")
        if not check.passed and check.fix:
            _say(f"      Fix: {check.fix}")
    if failed:
        raise typer.Exit(1)
    _say("\nThis machine is ready.")


@app.command()
def build_image() -> None:
    """Build the sandbox image. The first time, this downloads several GB."""
    try:
        built = sandbox.build_image()
    except MakotoError as error:
        _fail(str(error))
    if not built:
        _fail("The image could not be built. Docker's message is above.")
    _say(f"Built {sandbox.image_tag()}")


@app.command()
def run(
    paper: Annotated[str, typer.Argument(help="An arXiv ID, or a path to a PDF or text file.")],
    seeds: Annotated[
        int, typer.Option(min=MIN_SUCCESSFUL_SEEDS, help="How many times to repeat the full run.")
    ] = 3,
    max_gpu_minutes: Annotated[float, typer.Option(help="GPU time for the whole run.")] = 120,
    run_timeout: Annotated[float, typer.Option(help="Minutes allowed per seed.")] = 45,
    max_attempts: Annotated[int, typer.Option(min=1, help="Versions of the code to try.")] = 4,
    max_audit_revisions: Annotated[
        int, typer.Option(min=0, help="Times the Auditor may send the code back.")
    ] = 2,
) -> None:
    """Start a reproduction."""
    try:
        settings = Settings(
            seeds=seeds,
            max_gpu_minutes=max_gpu_minutes,
            run_timeout_minutes=run_timeout,
            max_attempts=max_attempts,
            max_audit_revisions=max_audit_revisions,
        )
    except ValidationError as error:
        problem = error.errors()[0]
        _fail(f"{problem['loc'][0]}: {problem['msg']}")
    try:
        load_config()  # checked before anything is downloaded
        loaded = load_paper(paper)
    except MakotoError as error:
        _fail(str(error))
    if loaded.was_cut:
        _say("The paper is very long, so only its first part will be read.")
    _continue(RunStore.create(RUNS, paper=loaded.source, text=loaded.text, settings=settings))


@app.command()
def demo() -> None:
    """Run a scripted example with no API key and no GPU."""
    _say("This demo uses a made-up paper and scripted agents. The training is real.")
    _say("Feedback at the approval step won't change anything, because the Reader is scripted.")
    store = RunStore.create(RUNS, paper=PAPER, text=PAPER_TEXT, settings=Settings(), demo=True)
    _continue(store)


@app.command()
def resume(run_id: str) -> None:
    """Continue an interrupted run."""
    _continue(_open(run_id))


@app.command(name="list")
def list_runs() -> None:
    """Show past runs and verdicts."""
    stores = RunStore.all(RUNS)
    if not stores:
        _say("There are no runs in this folder yet.")
        return
    table = Table()
    # The ID is needed to resume or report on a run, so it must never be cut short.
    table.add_column("Run", no_wrap=True, min_width=max(len(store.run_id) for store in stores))
    for name in ("Started (UTC)", "Paper", "Status"):
        table.add_column(name)
    for store in stores:
        info = store.info
        table.add_row(
            info.run_id,
            f"{info.started:%Y-%m-%d %H:%M}",
            _safe(info.paper),
            store.status(),
        )
    console.print(table)


@app.command()
def report(run_id: str) -> None:
    """Print a report."""
    try:
        text = _open(run_id).read_report()
    except MakotoError as error:
        _fail(str(error))
    text = _printable(text)
    if console.is_terminal:
        console.print(Markdown(text))
    else:
        typer.echo(text, nl=False)


def _continue(store: RunStore) -> None:
    _say(f"Run {store.run_id}")

    def notify(text: str) -> None:
        _say(f"  {text}")

    try:
        if store.info.demo:
            agents, runner = demo_agents(), DemoRunner()
        else:
            client = ModelClient(load_config(), record=store.log_event, notify=notify)
            agents, runner = real_agents(client), DockerRunner(store.run_id, notify)
        run_workflow(store, agents, runner, ask=_ask, notify=notify)
    except MakotoError as error:
        _fail(f"{error}\n\nTo continue this run later: makoto resume {store.run_id}")
    except (KeyboardInterrupt, typer.Abort):
        _say(f"\nStopped. Continue with: makoto resume {store.run_id}")
        raise typer.Exit(130) from None
    status = store.status()
    if status == "rejected":
        _say("Rejected. No code was written.")
        return
    _say(f"\nVerdict: {status}")
    _say(f"Report: {store.path / 'report.md'}")


def _ask(request: ApprovalRequest) -> Approval:
    _show(request)
    letters = {"a": Decision.APPROVE, "r": Decision.REJECT, "f": Decision.FEEDBACK}
    while True:
        answer = typer.prompt("[a]pprove, [r]eject or give [f]eedback").strip().lower()
        decision = letters.get(answer[:1])
        if decision is Decision.FEEDBACK:
            return Approval(decision=decision, feedback=typer.prompt("Feedback for the Reader"))
        if decision:
            return Approval(decision=decision)


def _show(request: ApprovalRequest) -> None:
    public, hidden, settings = request.spec.public, request.spec.hidden, request.settings
    target = format_value(hidden.target_value, public.metric_unit)
    direction = "higher" if public.higher_is_better else "lower"

    table = Table(show_header=False, title="Please check this before any code is written")
    table.add_column(style="bold", no_wrap=True)
    table.add_column()
    rows = [
        ("Paper", public.title),
        ("Claim", public.claim),
        ("Metric", f"{public.metric_name} ({direction} is better)"),
        ("Target", f"{target}, from {hidden.source_quote_location}"),
        ("Tolerance", format_difference(hidden.tolerance, public.metric_unit)),
        ("Dataset", public.dataset),
        ("Method", public.method),
    ]
    for item in public.hyperparameters:
        if item.source is ValueSource.ASSUMED:
            rows.append(("Assumption", f"{item.name} = {item.value}"))
    for missing in public.missing_details:
        rows.append(("Assumption", f"{missing.detail}: {missing.assumption}"))
    feasible = "yes" if public.feasible else "NO"
    budget = request.vram_budget_gb
    vram = "" if budget is None else f", {budget:g} GB of VRAM"
    rows += [
        ("Feasible", f"{feasible}. {public.feasibility_reason}"),
        (
            "Estimate",
            f"{public.estimated_vram_gb:g} GB of VRAM, "
            f"{public.estimated_gpu_minutes:g} GPU minutes",
        ),
        (
            "Budget",
            f"{settings.seeds} seeds, {settings.max_gpu_minutes:g} GPU minutes in total, "
            f"up to {settings.max_attempts} attempts{vram}",
        ),
    ]
    rows += [("Warning", warning) for warning in request.warnings]
    for name, value in rows:
        table.add_row(name, _safe(value))
    console.print(table)


def _open(run_id: str) -> RunStore:
    try:
        return RunStore.open(RUNS, run_id)
    except MakotoError as error:
        _fail(str(error))


def _say(message: str) -> None:
    console.print(Text(message), soft_wrap=True)


def _fail(message: str) -> NoReturn:
    typer.echo(message, err=True)
    raise typer.Exit(1)


def _safe(text: str) -> Text:
    """Text from a paper, shown as it is and not read as formatting."""
    return Text(_printable(text))


def _printable(text: str) -> str:
    """Drop control characters, which could otherwise rewrite what the terminal shows."""
    return "".join(c for c in text if c.isprintable() or c == "\n")
