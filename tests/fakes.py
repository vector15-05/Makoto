"""A scripted lab: real graph and run folder, fake agents and runner."""

from makoto.agents import Agents, LeadDecision
from makoto.graph import Approval, Decision, run_workflow
from makoto.runner import PrepareResult, failed_result
from makoto.schemas import AuditReport, ExperimentCode, RunResult, RunStatus

APPROVE = Approval(decision=Decision.APPROVE)
REJECT = Approval(decision=Decision.REJECT)

PASS = AuditReport(
    passed=True, issues=[], faithful_to_paper=True, leakage_found=False, hardcoding_found=False
)
FAIL = PASS.model_copy(update={"passed": False, "faithful_to_paper": False})


class FakeRunner:
    """Succeeds with 98.4, 98.5, 98.6 unless `outcomes` says otherwise.

    `outcomes` maps (attempt, mode, seed) to a value or a failed status.
    """

    def __init__(self, outcomes=None, seconds=60, prepare_results=(), before_run=None):
        self.outcomes = outcomes or {}
        self.seconds = seconds
        self.prepare_results = list(prepare_results)
        self.before_run = before_run or (lambda job: None)
        self.prepared = []
        self.ran = []

    def vram_budget_gb(self):
        return 3.1

    def prepare(self, work, data, timeout_seconds):
        self.prepared.append(data)
        return self.prepare_results.pop(0) if self.prepare_results else PrepareResult(RunStatus.OK)

    def run(self, job):
        assert job.out.is_dir() and not list(job.out.iterdir())
        self.before_run(job)
        self.ran.append((job.attempt, str(job.mode), job.seed))
        outcome = self.outcomes.get(self.ran[-1], 98.4 + job.seed / 10)
        if isinstance(outcome, str):
            log = f"seed {job.seed} failed near 98.4"
            return failed_result(job, RunStatus(outcome), self.seconds, log)
        return RunResult(
            attempt=job.attempt,
            seed=job.seed,
            mode=job.mode,
            status=RunStatus.OK,
            metric_value=outcome,
            metric_unit=job.metric_unit,
            peak_vram_gb=1,
            duration_seconds=self.seconds,
        )

    def rerun_commands(self, job, run_folder):
        return [f"run attempt {job.attempt}"]


class Lab:
    """Records everything the agents are told."""

    def __init__(self, store, spec, *, runner=None, audits=(PASS,), lead=None, answers=(APPROVE,)):
        self.store = store
        self.spec = spec
        self.runner = runner or FakeRunner()
        self.audits = list(audits)
        self.choose = lead or (lambda briefing: LeadDecision(action="engineer"))
        self.answers = list(answers)
        self.told = {"reader": [], "engineer": [], "auditor": [], "lead": [], "user": []}

    def run(self):
        agents = Agents(self._reader, self._engineer, self._auditor, self._lead)
        run_workflow(self.store, agents, self.runner, ask=self._ask)

    @property
    def report(self):
        from makoto.report import Report

        return Report.model_validate_json((self.store.path / "report.json").read_text())

    def _reader(self, request):
        self.told["reader"].append(request)
        return self.spec

    def _engineer(self, briefing):
        self.told["engineer"].append(briefing)
        return ExperimentCode(
            prepare_script="prepare()",
            experiment_script=f"train()  # version {briefing.attempt}",
            notes=f"version {briefing.attempt}, hoping for 98.4%",
        )

    def _auditor(self, request):
        self.told["auditor"].append(request)
        return self.audits.pop(0)

    def _lead(self, briefing):
        self.told["lead"].append(briefing)
        return self.choose(briefing)

    def _ask(self, request):
        self.told["user"].append(request)
        return self.answers.pop(0)
