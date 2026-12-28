"""The `makoto` command."""

import sys
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table
from rich.text import Text

from makoto import doctor as checks
from makoto import launch, sandbox
from makoto.errors import MakotoError
from makoto.graph import Approval, ApprovalRequest, Decision
from makoto.state import Settings
from makoto.store import RunStore
from makoto.verdict import MIN_SUCCESSFUL_SEEDS
from makoto.view import approval_rows, printable

RUNS = Path("runs")

app = typer.Typer(pretty_exceptions_enable=False)
console = Console()


@app.callback(invoke_without_command=True)
def main(context: typer.Context) -> None:
    """Reproduce one claim from a machine learning paper on your own GPU.

    Without a command, this opens the app.
    """
    if context.invoked_subcommand:
        return
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        typer.echo(context.get_help())
        return
    from makoto.tui import MakotoApp  # only loaded if needed, so the commands stay quick

    MakotoApp(RUNS).run()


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
        settings = launch.make_settings(
            seeds=seeds,
            max_gpu_minutes=max_gpu_minutes,
            run_timeout_minutes=run_timeout,
            max_attempts=max_attempts,
            max_audit_revisions=max_audit_revisions,
        )
        store, was_cut = launch.new_run(RUNS, paper, settings)
    except MakotoError as error:
        _fail(str(error))
    if was_cut:
        _say("The paper is very long, so only its first part will be read.")
    _continue(store)


@app.command()
def demo() -> None:
    """Run a scripted example with no API key and no GPU."""
    _say("This demo uses a made-up paper and scripted agents. The training is real.")
    _say("Feedback at the approval step won't change anything, because the Reader is scripted.")
    _continue(launch.new_demo(RUNS))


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
    text = printable(text)
    if console.is_terminal:
        console.print(Markdown(text))
    else:
        typer.echo(text, nl=False)


@app.command()
def bench(
    file: Annotated[Path, typer.Argument(help="A benchmark file, such as bench/papers.yaml.")],
    no_auditor: Annotated[bool, typer.Option(help="Accept every result unchecked.")] = False,
) -> None:
    """Run a benchmark. It approves its own runs, and continues where it stopped."""
    from makoto.bench import Bench

    problem = None
    try:
        benchmark = Bench(RUNS, file, audited=not no_auditor)
        limit = len(benchmark.cases) * Settings().max_gpu_minutes
        _say(f"{len(benchmark.cases)} papers, up to {limit:g} GPU minutes in total.")
        benchmark.run(_say)
    except MakotoError as error:
        problem = f"{error}\n\nTo continue the benchmark later, run the same command again."
    except KeyboardInterrupt:
        _say("\nStopped. To continue, run the same command again.")
        raise typer.Exit(130) from None
    if problem:
        _fail(problem)
    path = benchmark.write_summary()
    _say("\n" + path.read_text(encoding="utf-8"))
    _say(f"Saved in {path}")


@app.command()
def mcp() -> None:
    """Let tools such as Claude Code read past runs. They start this command themselves."""
    from makoto.mcp_server import build_server

    build_server(RUNS).run("stdio")


def _continue(store: RunStore) -> None:
    _say(f"Run {store.run_id}")

    def notify(text: str) -> None:
        _say(f"  {text}")

    try:
        launch.continue_run(store, _ask, notify)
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
    while True:
        answer = typer.prompt("[a]pprove, [r]eject or give [f]eedback").strip().lower()
        decision = launch.LETTERS.get(answer[:1])
        if decision is Decision.FEEDBACK:
            return Approval(decision=decision, feedback=typer.prompt("Feedback for the Reader"))
        if decision:
            return Approval(decision=decision)


def _show(request: ApprovalRequest) -> None:
    table = Table(show_header=False, title="Please check this before any code is written")
    table.add_column(style="bold", no_wrap=True)
    table.add_column()
    for name, value in approval_rows(request):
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
    return Text(printable(text))
